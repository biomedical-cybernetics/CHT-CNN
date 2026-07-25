#!/usr/bin/env python3
"""Export the per-layer sparse topology (Conv2d_CHT masks) from a trained
checkpoint into a MATLAB .mat file, so the topological measures in
`compute_topological_measures_v3.m` / `lcp_corr_and_LCDP_bipartite.m` can be
run on them.

Each Conv2d_CHT layer's connectivity is a *bipartite* graph between input
channels (c_in) and output channels (c_out); its adjacency is the binary
`mask` buffer of shape (c_out, c_in). For element-wise masks of shape
(c_out, c_in, k, k) a channel pair counts as connected if ANY kernel entry is
active.

Usage:
    python analysis/export_topology_mats.py --ckpt /path/to/resume.pth \
        --out  /path/to/topology.mat

Output .mat contents (1-based cell arrays on the MATLAB side):
    names{i}   : char, layer name (e.g. 'resnet.layer1.0.conv1')
    bip{i}     : double [c_out x c_in], bipartite adjacency (0/1)
    cout(i)    : number of output-channel nodes
    cin(i)     : number of input-channel nodes
    sparsity(i): fraction of missing links in that layer
"""
import argparse
import os
import re
import sys

# Some checkpoints (e.g. *-best-acc.pth) pickle repo objects (Args / CHTConfig),
# so torch.load must be able to import the repo's modules. Make the CHT-Conv
# root importable and give config.py's DISK_BASE/CKPT_DIR a placeholder.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)
os.environ.setdefault('DISK_BASE', _REPO_ROOT)
os.environ.setdefault('CKPT_DIR', '.')

import numpy as np
import torch


def _extract_masks(state_dict):
    """Return an ordered list of (layer_name, binary_adjacency np.uint8[c_out,c_in])."""
    layers = []
    for key, tensor in state_dict.items():
        if not key.endswith('.mask'):
            continue
        name = key[: -len('.mask')]
        m = tensor.detach().cpu()
        if m.dim() == 4:            # (c_out, c_in, k, k) element-wise -> channel adjacency
            m = (m != 0).any(dim=3).any(dim=2)
        elif m.dim() != 2:          # (c_out, c_in) channel-wise
            m = m.reshape(m.shape[0], -1)
        adj = (m != 0).to(torch.uint8).numpy()
        layers.append((name, adj))
    return layers


def _build_global_chain(layers):
    """Assemble the whole network as ONE connected layered (multipartite) graph.

    Node groups follow the feed-forward chain of channel tensors:
        G0 = input channels of the first conv,
        Gk = output channels of conv k (== input channels of conv k+1).
    The output channels of conv k are the SAME nodes as the input channels of
    conv k+1, so they are shared (not duplicated). The result is a symmetric,
    zero-diagonal block-tridiagonal adjacency A over sum(group_sizes) nodes.

    Returns (A_csc, group_sizes, group_names) or raises if the chain is broken
    (e.g. ResNet skip connections make out_k != in_{k+1}).
    """
    import numpy as _np

    names = [n for n, _ in layers]
    adjs = [a for _, a in layers]

    # group sizes: input of first layer, then output of every layer
    group_sizes = [adjs[0].shape[1]] + [a.shape[0] for a in adjs]
    # verify the chain (out_k == in_{k+1}); node sharing requires this
    for k, a in enumerate(adjs):
        out_k, in_k = a.shape
        if in_k != group_sizes[k]:
            raise ValueError(
                f'Chain broken at layer {k} ("{names[k]}"): c_in={in_k} but the '
                f'previous group has {group_sizes[k]} nodes. The global "chain" '
                f'construction only supports a clean feed-forward chain (e.g. VGG). '
                f'ResNet skip/downsample connections need explicit handling.'
            )

    offsets = _np.cumsum([0] + group_sizes)
    N = int(offsets[-1])
    A = _np.zeros((N, N), dtype=_np.float64)
    for k, a in enumerate(adjs):
        out_k, in_k = a.shape
        r0 = offsets[k + 1]      # output side = group k+1
        c0 = offsets[k]          # input side  = group k
        A[r0:r0 + out_k, c0:c0 + in_k] = a
        A[c0:c0 + in_k, r0:r0 + out_k] = a.T

    try:
        from scipy.sparse import csc_matrix
        A_out = csc_matrix(A)
    except ImportError:
        A_out = A
    return A_out, _np.array(group_sizes, dtype=_np.float64)


def _tensor_to_channel_adj(t):
    """Reduce a conv weight/mask tensor to a binary channel adjacency (c_out, c_in)."""
    a = t.detach().cpu()
    if a.dim() == 4:                       # (c_out, c_in, k, k)
        a = (a != 0).any(dim=3).any(dim=2)
    elif a.dim() != 2:
        a = (a.reshape(a.shape[0], -1) != 0)
    return (a != 0).to(torch.uint8).numpy()


def _build_global_resnet(state):
    """Assemble a ResNet (BasicBlock) as ONE connected graph, encoding skips.

    Per block(in->out): x_in --conv1--> mid --conv2--> out, plus a skip edge
    x_in --> out that is either an identity (diagonal, when in==out) or the
    dense downsample 1x1 conv (full bipartite). `out` therefore receives edges
    from both conv2 and the skip, exactly mirroring the residual addition.
    Requires masks named '...convX.mask' and dense downsample weights
    '...downsample.0.weight' (ResNet18/34 BasicBlock layout).
    """
    def norm(k):
        return k[len('module.'):] if k.startswith('module.') else k

    masks, ds = {}, {}
    for k, v in state.items():
        nk = norm(k)
        if nk.endswith('.mask'):
            masks[nk[:-len('.mask')]] = _tensor_to_channel_adj(v)
        else:
            m = re.search(r'(layer\d+\.\d+\.downsample\.0)\.weight$', nk)
            if m:
                ds[m.group(1)] = _tensor_to_channel_adj(v)

    # stem conv (a 'conv1' that is NOT inside a residual layer)
    stem_name = next((n for n in masks
                      if n.split('.')[-1] == 'conv1' and '.layer' not in ('.' + n)), None)
    if stem_name is None:
        raise ValueError('ResNet global graph: stem conv (conv1) mask not found.')

    block_re = re.compile(r'(?:^|\.)layer(\d+)\.(\d+)\.conv1$')
    blocks = []
    for name in masks:
        m = block_re.search(name)
        if m:
            prefix = name[:name.rfind('conv1')]        # e.g. 'resnet.layer1.0.'
            blocks.append((int(m.group(1)), int(m.group(2)), prefix))
    if not blocks:
        raise ValueError('ResNet global graph: no BasicBlock conv1/conv2 masks found.')
    blocks.sort(key=lambda t: (t[0], t[1]))

    sizes, edges = [], []           # edges: (out_group_idx, in_group_idx, adj)

    def add_group(n):
        sizes.append(int(n))
        return len(sizes) - 1

    stem = masks[stem_name]                     # (c_out, c_in)
    g_in = add_group(stem.shape[1])
    prev = add_group(stem.shape[0])
    edges.append((prev, g_in, stem))

    for (_, _, prefix) in blocks:
        # BasicBlock has conv1,conv2; Bottleneck has conv1,conv2,conv3. Chain
        # them in order; each intermediate conv output is its own node group,
        # and the LAST conv's output is the block output that receives the skip.
        convs = [masks[prefix + cn] for cn in ('conv1', 'conv2', 'conv3')
                 if (prefix + cn) in masks]
        cur = prev
        for cadj in convs:
            g = add_group(cadj.shape[0])
            edges.append((g, cur, cadj))        # conv: cur -> g
            cur = g
        g_out = cur                             # block output = last conv output
        out_ch = convs[-1].shape[0]
        ds_key = prefix.rstrip('.') + '.downsample.0'
        if ds_key in ds:
            edges.append((g_out, prev, ds[ds_key]))                       # downsample skip
        else:
            edges.append((g_out, prev, np.eye(out_ch, sizes[prev], dtype=np.uint8)))  # identity skip
        prev = g_out

    offsets = np.cumsum([0] + sizes)
    N = int(offsets[-1])
    A = np.zeros((N, N), dtype=np.float64)
    for (rg, cg, adj) in edges:
        r0, c0 = int(offsets[rg]), int(offsets[cg])
        R, C = adj.shape
        A[r0:r0 + R, c0:c0 + C] = adj
        A[c0:c0 + C, r0:r0 + R] = adj.T
    np.fill_diagonal(A, 0)          # zero-diagonal as the measures expect
    try:
        from scipy.sparse import csc_matrix
        A = csc_matrix(A)
    except ImportError:
        pass
    return A, np.array(sizes, dtype=np.float64)


def main():
    ap = argparse.ArgumentParser(description='Export Conv2d_CHT topology to .mat')
    ap.add_argument('--ckpt', required=True, help='Path to resume.pth (or a raw state_dict .pth)')
    ap.add_argument('--out', default=None, help='Output .mat path (default: <ckpt_dir>/topology.mat)')
    ap.add_argument('--global', dest='global_graph', action='store_true',
                    help='Also export the whole network as one connected layered '
                         'graph (construction A; clean chain, best for VGG).')
    args = ap.parse_args()

    try:
        from scipy.io import savemat
    except ImportError as e:
        raise ImportError('This exporter needs scipy (pip install scipy).') from e

    ckpt = torch.load(args.ckpt, map_location='cpu', weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt

    layers = _extract_masks(state)
    if not layers:
        raise RuntimeError(f'No ".mask" buffers found in {args.ckpt}. '
                           f'Is this a Conv2d_CHT checkpoint?')

    n = len(layers)
    names = np.empty((n,), dtype=object)
    bip = np.empty((n,), dtype=object)
    cout = np.zeros((n,), dtype=np.float64)
    cin = np.zeros((n,), dtype=np.float64)
    sparsity = np.zeros((n,), dtype=np.float64)

    for i, (name, adj) in enumerate(layers):
        names[i] = name
        bip[i] = adj.astype(np.float64)   # MATLAB likes double
        co, ci = adj.shape
        cout[i] = co
        cin[i] = ci
        active = int(adj.sum())
        sparsity[i] = 1.0 - active / (co * ci)
        print(f'[{i+1:2d}/{n}] {name:40s} c_out={co:4d} c_in={ci:4d} '
              f'active={active:8d} sparsity={sparsity[i]:.4f}')

    out_dict = {'names': names, 'bip': bip, 'cout': cout, 'cin': cin, 'sparsity': sparsity}

    if args.global_graph:
        is_resnet = any(re.search(r'layer\d+\.\d+\.conv1\.mask$', k) for k in state.keys())
        if is_resnet:
            print('\n[global] detected ResNet BasicBlock layout -> encoding residual skips')
            A_global, group_sizes = _build_global_resnet(state)
        else:
            print('\n[global] detected feed-forward chain layout (e.g. VGG)')
            A_global, group_sizes = _build_global_chain(layers)
        out_dict['A_global'] = A_global
        out_dict['group_sizes'] = group_sizes
        n_nodes = int(group_sizes.sum())
        n_edges = int(A_global.sum() / 2)
        print(f'[global] connected graph: {n_nodes} nodes across '
              f'{len(group_sizes)} channel-stages, {n_edges} edges.')

    out = args.out or os.path.join(os.path.dirname(os.path.abspath(args.ckpt)), 'topology.mat')
    savemat(out, out_dict)
    print(f'\n[OK] Wrote {n} layers'
          f'{" + global graph" if args.global_graph else ""} to {out}')


if __name__ == '__main__':
    main()
