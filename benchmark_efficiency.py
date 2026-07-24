#!/usr/bin/env python3
"""Empirical efficiency benchmark for CHT-Conv (non-distributed, CIFAR-scale).

Answers the reviewer request for practical-efficiency evidence by measuring, for
each configuration (dense / element-wise-SET / CHTss(CM)):

  * Parameters:      total (dense storage) vs active (mask-weighted) + sparsity
  * Compute:         dense conv MACs vs effective (mask-weighted) conv MACs
  * Inference:       latency (ms/batch) and throughput (images/sec)
  * Memory:          peak activation+weight memory (CUDA)
  * (optional) one training step wall-clock
  * Structured compressibility: how many conv in/out channels are *fully* dead
    and could therefore be physically removed -> the part of the sparsity that
    can translate into real hardware speedup.

IMPORTANT (read before interpreting the numbers)
------------------------------------------------
In this codebase the sparsity is *simulated*: forward computes
``F.conv2d(x, weight * mask)`` on a full-size weight tensor. So raw
latency/throughput/memory of the masked model are (by construction) ~equal to
dense, and CM additionally pays a small glia overhead. The genuinely favorable,
honest metrics are:
  (1) active params + effective MACs  (theoretical efficiency, real reduction),
  (2) accuracy at iso-MACs            (measured from your training runs),
  (3) structured compressibility      (CM's [c_out,c_in] block mask can drop
      whole channels; element-wise [c_out,c_in,K,K] almost never can) -> this is
      the structural reason CM is more hardware-friendly than element-wise SET.

Usage
-----
Compare all three configs of one arch/dataset in a single run:

    python benchmark_efficiency.py --arch res18 --dataset cifar100 \
        --batch-size 128 --iters 50 --warmup 10

Or benchmark a single explicit preset:

    python benchmark_efficiency.py --preset res18-cifar100-chtss \
        --override sparsity=0.703 link_update_ratio=0.05 use_glia=True \
                   glia_hiddensize=4 glia_nonlinear=learnable_sigmoid \
                   glia_pooling_type=avg --label "CM"
"""
from __future__ import annotations

import os

# Some imports (config.py -> models) expect these env vars; set harmless
# placeholders when unset so the benchmark can run standalone.
os.environ.setdefault('DISK_BASE', os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('CKPT_DIR', os.path.dirname(os.path.abspath(__file__)))

import argparse
import contextlib
import io
import statistics
from dataclasses import fields

import torch
import torch.nn as nn


# ---------------------------------------------------------------------------
# arch / dataset registries
# ---------------------------------------------------------------------------
ARCH_TOKENS = ('res18', 'res50', 'vgg16')

DATASET_META = {
    'cifar10':  {'num_classes': 10,  'input_hw': 32},
    'cifar100': {'num_classes': 100, 'input_hw': 32},
    'tiny':     {'num_classes': 200, 'input_hw': 64},
}

# The three configurations we compare, expressed as (preset suffix, overrides).
# These mirror scripts/r18-dense.sh / r18-setch.sh / r18-ch.sh.
MODE_SPECS = {
    'dense': ('chtss', {'sparsity': 0.0, 'link_update_ratio': 0.0, 'use_glia': False}),
    'set':   ('set',   {'link_update_ratio': 0.05, 'use_glia': False}),
    # NOTE: use_ss=False so the freshly-built CM mask initializes at the TARGET
    # sparsity (0.70) instead of ss_sparsity_initial (0.50). With use_ss=True the
    # scheduled-sparsity schedule only reaches 0.70 during training, which would
    # make an untrained model report ~50% and mismatch SET. (For --checkpoint
    # runs this is irrelevant; the real trained mask is used.)
    'cm':    ('chtss', {'link_update_ratio': 0.05, 'use_ss': False, 'use_glia': True,
                        'glia_hiddensize': 4, 'glia_nonlinear': 'learnable_sigmoid',
                        'glia_pooling_type': 'avg'}),
}


@contextlib.contextmanager
def _silence_stdout():
    with contextlib.redirect_stdout(io.StringIO()):
        yield


def _coerce(value: str, ref):
    """Coerce a CLI string to the type of the reference default value."""
    if isinstance(ref, bool):
        return str(value).lower() in ('1', 'true', 'yes', 'y')
    if isinstance(ref, int) and not isinstance(ref, bool):
        try:
            return int(value)
        except ValueError:
            return float(value)
    if isinstance(ref, float):
        return float(value)
    return value


def build_args_from_preset(preset_name: str, **overrides):
    """Merge argparse defaults + preset config + overrides into an Args object."""
    import argparse as _ap
    from arg_parser import Args, create_parser
    from preset import get_preset_config

    parser = create_parser()
    kw = {}
    for action in parser._actions:
        dest = getattr(action, 'dest', None)
        if dest in (None, 'help'):
            continue
        default = getattr(action, 'default', None)
        if default is _ap.SUPPRESS:
            continue
        kw[dest] = default
    kw.update(get_preset_config(preset_name))
    kw.update(overrides)
    return Args.from_namespace(_ap.Namespace(**kw))


def build_model(preset_name: str, overrides: dict, num_classes: int):
    """Instantiate the CHT model for a preset (+overrides) with the given classes."""
    import models
    from models import CHTConfig

    args = build_args_from_preset(preset_name, **overrides)
    cht_config = CHTConfig(**{f.name: getattr(args, f.name) for f in fields(CHTConfig)})

    model_type = getattr(args, 'model_type', None)
    if not hasattr(models, model_type):
        raise ValueError(f'Unknown model_type {model_type!r} for preset {preset_name!r}')
    with _silence_stdout():
        model = getattr(models, model_type)(cht_config, num_classes)
    return model, model_type


def get_conv_cls():
    from models import Conv2d_CHT
    return Conv2d_CHT


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def _mask_to_channel_2d(mask: torch.Tensor) -> torch.Tensor:
    """Reduce a mask to a [c_out, c_in] boolean of "any active connection".

    Works for both CM masks ([c_out, c_in]) and element-wise masks
    ([c_out, c_in, K, K]).
    """
    if mask.dim() == 2:
        return mask.bool()
    return mask.flatten(2).any(dim=2).bool()


def _active_weight_scalars(module) -> int:
    """Number of weight scalars that survive the mask (participate in MACs)."""
    w = module.weight
    mask = module.mask
    if mask.shape == w.shape:
        return int(mask.sum().item())
    # CM: mask [c_out, c_in] gates whole KxK kernels.
    ks = module.kernel_size
    kk = ks * ks if isinstance(ks, int) else int(ks[0] * ks[1])
    return int(mask.sum().item()) * kk


def param_stats(model, conv_cls) -> dict:
    total = sum(p.numel() for p in model.parameters())
    conv_slots = 0
    conv_active = 0
    active = 0
    for m in model.modules():
        if isinstance(m, conv_cls):
            conv_slots += m.weight.numel()
            ca = _active_weight_scalars(m)
            conv_active += ca
            active += ca
            if getattr(m, 'bias', None) is not None:
                active += m.bias.numel()
        elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.GroupNorm, nn.LayerNorm, nn.Linear)):
            active += sum(p.numel() for p in m.parameters(recurse=False))
    return {
        'params_total': total,
        'params_active': active,
        'conv_slots': conv_slots,
        'conv_active': conv_active,
        'conv_sparsity': (1.0 - conv_active / conv_slots) if conv_slots else 0.0,
    }


def flops_stats(model, conv_cls, x) -> dict:
    """Measure dense vs effective conv MACs via forward hooks (single pass)."""
    records = []

    def make_hook(mod):
        def hook(_m, _inp, out):
            oh, ow = out.shape[-2], out.shape[-1]
            dense = mod.weight.numel() * oh * ow
            eff = _active_weight_scalars(mod) * oh * ow
            records.append((dense, eff))
        return hook

    handles = [m.register_forward_hook(make_hook(m))
               for m in model.modules() if isinstance(m, conv_cls)]
    linear_macs = 0
    try:
        with _silence_stdout(), torch.no_grad():
            model.eval()
            _ = model(x)
    finally:
        for h in handles:
            h.remove()
    # dense Linear MACs (identical across configs; reported for completeness).
    for m in model.modules():
        if isinstance(m, nn.Linear):
            linear_macs += m.in_features * m.out_features
    dense_conv = sum(d for d, _ in records)
    eff_conv = sum(e for _, e in records)
    return {
        'conv_macs_dense': dense_conv,
        'conv_macs_effective': eff_conv,
        'linear_macs': linear_macs,
        'macs_dense_total': dense_conv + linear_macs,
        'macs_effective_total': eff_conv + linear_macs,
    }


def structured_compressibility(model, conv_cls) -> dict:
    """Count conv in/out channels that are *fully* dead (removable)."""
    tot_out = tot_in = dead_out = dead_in = 0
    for m in model.modules():
        if not isinstance(m, conv_cls):
            continue
        mask2d = _mask_to_channel_2d(m.mask)
        tot_out += mask2d.shape[0]
        tot_in += mask2d.shape[1]
        dead_out += int((~mask2d.any(dim=1)).sum().item())
        dead_in += int((~mask2d.any(dim=0)).sum().item())
    return {
        'out_channels_total': tot_out,
        'out_channels_dead': dead_out,
        'in_channels_total': tot_in,
        'in_channels_dead': dead_in,
        'removable_out_frac': (dead_out / tot_out) if tot_out else 0.0,
        'removable_in_frac': (dead_in / tot_in) if tot_in else 0.0,
    }


def measure_latency(model, x, iters: int, warmup: int) -> dict:
    model.eval()
    cuda = x.is_cuda
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(x)
        if cuda:
            torch.cuda.synchronize()
            times = []
            for _ in range(iters):
                start = torch.cuda.Event(enable_timing=True)
                end = torch.cuda.Event(enable_timing=True)
                start.record()
                _ = model(x)
                end.record()
                torch.cuda.synchronize()
                times.append(start.elapsed_time(end))  # ms
        else:
            import time
            times = []
            for _ in range(iters):
                t0 = time.perf_counter()
                _ = model(x)
                times.append((time.perf_counter() - t0) * 1000.0)
    mean_ms = statistics.mean(times)
    std_ms = statistics.pstdev(times) if len(times) > 1 else 0.0
    bs = x.shape[0]
    return {
        'latency_ms_mean': mean_ms,
        'latency_ms_std': std_ms,
        'throughput_img_s': bs * 1000.0 / mean_ms if mean_ms > 0 else float('nan'),
    }


def measure_peak_memory(model, x) -> float:
    if not x.is_cuda:
        return float('nan')
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    model.eval()
    with torch.no_grad():
        _ = model(x)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024.0 ** 2)  # MB


def measure_train_step(model, x, num_classes: int, iters: int, warmup: int) -> dict:
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    crit = nn.CrossEntropyLoss()
    y = torch.randint(0, num_classes, (x.shape[0],), device=x.device)
    cuda = x.is_cuda

    def one_step():
        opt.zero_grad(set_to_none=True)
        out = model(x)
        loss = crit(out, y)
        loss.backward()
        opt.step()

    with _silence_stdout():
        for _ in range(warmup):
            one_step()
    if cuda:
        torch.cuda.synchronize()
        times = []
        for _ in range(iters):
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            one_step()
            e.record()
            torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    else:
        import time
        times = []
        for _ in range(iters):
            t0 = time.perf_counter()
            one_step()
            times.append((time.perf_counter() - t0) * 1000.0)
    return {'train_step_ms_mean': statistics.mean(times)}


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------
def _load_state_dict_into(model, sd):
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if missing:
        print(f'[warn] {len(missing)} missing keys when loading checkpoint (e.g. {missing[:3]})')
    if unexpected:
        print(f'[warn] {len(unexpected)} unexpected keys (e.g. {unexpected[:3]})')


def build_from_checkpoint(path, fallback_num_classes):
    """Build the exact trained model from a checkpoint that stores 'model_config'
    (as saved by save_checkpoint_for_training / save_resume_checkpoint), then load
    its weights + mask buffers. Works with the old 'processX-best-acc.pth' files:
    those store {'model_state_dict': raw_model.state_dict(), 'model_config': {...}}
    with masks included (mask is a registered buffer) and no 'module.' prefix.

    Returns (model, model_type, num_classes) or None if the checkpoint has no
    usable model_config (caller should then build from preset)."""
    import models
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if not (isinstance(ckpt, dict) and isinstance(ckpt.get('model_config'), dict)
            and ckpt['model_config'].get('cht_config') is not None):
        return None
    mc = ckpt['model_config']
    num_classes = mc.get('num_classes', fallback_num_classes)
    model_type = mc['model_type']
    model = getattr(models, model_type)(mc['cht_config'], num_classes)
    sd = ckpt.get('model_state_dict', ckpt)
    _load_state_dict_into(model, sd)
    return model, model_type, num_classes


def load_checkpoint_into(model, path):
    """Fallback loader: load a state_dict into an already-built model."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    sd = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt
    _load_state_dict_into(model, sd)
    return model


def maybe_percolate(model, do):
    """Optionally run the model's own percolation to propagate dead channels
    (turns scattered dead rows/cols into structured channel sparsity)."""
    if do and hasattr(model, 'percolate'):
        with _silence_stdout(), torch.no_grad():
            model.percolate(verbose=False)


def _time_module(mod, x, iters, warmup):
    mod.eval()
    with torch.no_grad():
        for _ in range(warmup):
            _ = mod(x)
        if x.is_cuda:
            torch.cuda.synchronize()
            ts = []
            for _ in range(iters):
                s = torch.cuda.Event(enable_timing=True)
                e = torch.cuda.Event(enable_timing=True)
                s.record(); _ = mod(x); e.record()
                torch.cuda.synchronize()
                ts.append(s.elapsed_time(e))
        else:
            import time
            ts = []
            for _ in range(iters):
                t0 = time.perf_counter(); _ = mod(x)
                ts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.mean(ts)


def _profile_conv_shapes(model, conv_cls, x):
    """Capture each conv's input shape + geometry in one forward pass."""
    shape_map = {}

    def hook(m, inp, _out):
        shape_map[id(m)] = tuple(inp[0].shape)

    handles = [m.register_forward_hook(hook)
               for m in model.modules() if isinstance(m, conv_cls)]
    try:
        with _silence_stdout(), torch.no_grad():
            model.eval(); _ = model(x)
    finally:
        for h in handles:
            h.remove()

    info = []
    for m in model.modules():
        if not isinstance(m, conv_cls):
            continue
        if id(m) not in shape_map:
            continue
        _, c_in, hh, ww = shape_map[id(m)]
        mask2d = _mask_to_channel_2d(m.mask)
        ks = m.kernel_size
        k = ks if isinstance(ks, int) else ks[0]
        st = m.stride if isinstance(m.stride, int) else m.stride[0]
        pd = m.padding if isinstance(m.padding, int) else m.padding[0]
        info.append({
            'c_in': int(c_in), 'c_out': int(mask2d.shape[0]),
            'H': int(hh), 'W': int(ww), 'k': int(k), 'stride': int(st), 'padding': int(pd),
            'keep_in': int(mask2d.any(dim=0).sum().item()),
            'keep_out': int(mask2d.any(dim=1).sum().item()),
        })
    return info


def measure_compact_speedup(info, batch, iters, warmup, device):
    """Per-layer wall-clock: dense conv vs channel-compacted conv (dead in/out
    channels physically removed). Isolated per layer so it is safe for residual
    nets. Reports summed times and the achievable speedup."""
    dense_ms = 0.0
    compact_ms = 0.0
    for r in info:
        dense = nn.Conv2d(r['c_in'], r['c_out'], r['k'],
                          stride=r['stride'], padding=r['padding'], bias=False).to(device)
        xin = torch.randn(batch, r['c_in'], r['H'], r['W'], device=device)
        dense_ms += _time_module(dense, xin, iters, warmup)

        n_in = max(1, r['keep_in'])
        n_out = max(1, r['keep_out'])
        compact = nn.Conv2d(n_in, n_out, r['k'],
                            stride=r['stride'], padding=r['padding'], bias=False).to(device)
        xin2 = torch.randn(batch, n_in, r['H'], r['W'], device=device)
        compact_ms += _time_module(compact, xin2, iters, warmup)
        del dense, compact, xin, xin2
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return {
        'compact_conv_dense_ms': dense_ms,
        'compact_conv_compact_ms': compact_ms,
        'compact_speedup': (dense_ms / compact_ms) if compact_ms > 0 else float('nan'),
    }


def run_one(label, preset_name, overrides, num_classes, input_hw, args, device):
    conv_cls = get_conv_cls()
    built = None
    if args.checkpoint:
        # Prefer building the exact trained model from the checkpoint's own
        # model_config (auto-matches arch / num_classes / glia). Falls back to
        # preset + state_dict load if the checkpoint has no model_config.
        with _silence_stdout():
            built = build_from_checkpoint(args.checkpoint, num_classes)
    if built is not None:
        model, model_type, num_classes = built
    else:
        model, model_type = build_model(preset_name, overrides, num_classes)
        if args.checkpoint:
            load_checkpoint_into(model, args.checkpoint)
    maybe_percolate(model, args.percolate)
    model = model.to(device)
    x = torch.randn(args.batch_size, 3, input_hw, input_hw, device=device)

    res = {'label': label, 'preset': preset_name, 'model_type': model_type}
    res.update(param_stats(model, conv_cls))
    res.update(flops_stats(model, conv_cls, x))
    res.update(structured_compressibility(model, conv_cls))
    res.update(measure_latency(model, x, args.iters, args.warmup))
    res['peak_mem_mb'] = measure_peak_memory(model, x)
    if args.train_step:
        res.update(measure_train_step(model, x, num_classes, max(5, args.iters // 5), args.warmup))
    if args.compact:
        info = _profile_conv_shapes(model, conv_cls, x)
        res.update(measure_compact_speedup(info, args.batch_size, args.iters, args.warmup, device))
    del model, x
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return res


def _fmt_int(n):
    return f'{n:,}'


def print_table(results, args):
    def col(key, fn=lambda v: v):
        return [fn(r.get(key)) for r in results]

    labels = [r['label'] for r in results]
    print('\n' + '=' * 78)
    print(f'Efficiency benchmark  |  batch={args.batch_size}  device={args.device}  '
          f'iters={args.iters} (warmup {args.warmup})')
    print('=' * 78)

    def row(name, key, fmt):
        vals = '  '.join(f'{fmt(r.get(key)):>16}' for r in results)
        print(f'{name:<30}{vals}')

    print(f'{"metric":<30}' + '  '.join(f'{l:>16}' for l in labels))
    print('-' * 78)
    row('params total', 'params_total', lambda v: _fmt_int(v))
    row('params active (mask)', 'params_active', lambda v: _fmt_int(v))
    row('conv sparsity %', 'conv_sparsity', lambda v: f'{100*v:.2f}')
    row('conv MACs dense', 'conv_macs_dense', lambda v: _fmt_int(v))
    row('conv MACs effective', 'conv_macs_effective', lambda v: _fmt_int(v))
    # effective/dense ratio (total)
    ratios = []
    for r in results:
        d = r.get('macs_dense_total', 0)
        e = r.get('macs_effective_total', 0)
        ratios.append(f'{100*e/d:.2f}' if d else 'n/a')
    print(f'{"  -> total eff/dense %":<30}' + '  '.join(f'{v:>16}' for v in ratios))
    row('latency ms/batch', 'latency_ms_mean', lambda v: f'{v:.3f}')
    row('throughput img/s', 'throughput_img_s', lambda v: f'{v:.1f}')
    row('peak mem MB', 'peak_mem_mb', lambda v: f'{v:.1f}' if v == v else 'n/a')
    if args.train_step:
        row('train step ms', 'train_step_ms_mean', lambda v: f'{v:.3f}' if v else 'n/a')
    print('-' * 78)
    print('Structured compressibility (fully-dead channels that can be physically removed):')
    row('removable out-ch %', 'removable_out_frac', lambda v: f'{100*v:.2f}')
    row('removable in-ch %', 'removable_in_frac', lambda v: f'{100*v:.2f}')
    if args.compact:
        print('-' * 78)
        print('Materialized channel-compaction (per-layer conv wall-clock, isolated):')
        row('conv dense ms (sum)', 'compact_conv_dense_ms', lambda v: f'{v:.3f}' if v is not None else 'n/a')
        row('conv compact ms (sum)', 'compact_conv_compact_ms', lambda v: f'{v:.3f}' if v is not None else 'n/a')
        row('compact speedup x', 'compact_speedup', lambda v: f'{v:.2f}' if v is not None else 'n/a')
    print('=' * 78)
    print('Notes:')
    print(' - latency/throughput/peak-mem are measured on masked-DENSE execution')
    print('   (forward runs F.conv2d on weight*mask), so they are ~equal across')
    print('   configs by construction; CM also pays a small glia overhead.')
    print(' - The real efficiency story is: active params / effective MACs (theory)')
    print('   + accuracy@iso-MACs (from training) + structured compressibility.')
    print(' - For CM ([c_out,c_in] block mask) removable channels can be >0 and')
    print('   translate to real speedup; element-wise masks rarely produce dead')
    print('   channels (compare against the CHT-Conv-Element benchmark).')


def parse_overrides(items):
    ov = {}
    for it in items or []:
        if '=' not in it:
            continue
        k, v = it.split('=', 1)
        ov[k.strip()] = v.strip()
    return ov


def _apply_typed_overrides(preset_name, raw_overrides):
    """Coerce raw string overrides to the types of the merged defaults."""
    if not raw_overrides:
        return {}
    import argparse as _ap
    from arg_parser import create_parser
    from preset import get_preset_config
    parser = create_parser()
    ref = {}
    for action in parser._actions:
        dest = getattr(action, 'dest', None)
        if dest and dest != 'help':
            ref[dest] = getattr(action, 'default', None)
    ref.update(get_preset_config(preset_name))
    typed = {}
    for k, v in raw_overrides.items():
        typed[k] = _coerce(v, ref.get(k, v))
    return typed


def main():
    p = argparse.ArgumentParser(description='CHT-Conv practical-efficiency benchmark')
    p.add_argument('--arch', choices=ARCH_TOKENS, default=None,
                   help='Compare dense/set/cm for this arch (with --dataset).')
    p.add_argument('--dataset', choices=sorted(DATASET_META.keys()), default='cifar100')
    p.add_argument('--modes', default='dense,set,cm',
                   help='Comma list among dense,set,cm (only with --arch).')
    p.add_argument('--preset', default=None, help='Explicit single preset name.')
    p.add_argument('--override', nargs='*', default=None, help='key=val overrides.')
    p.add_argument('--label', default=None, help='Label for a single --preset run.')
    p.add_argument('--batch-size', type=int, default=128)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--warmup', type=int, default=10)
    p.add_argument('--train-step', action='store_true', help='Also time one train step.')
    p.add_argument('--compact', action='store_true',
                   help='Measure per-layer dense-vs-channel-compacted conv wall-clock.')
    p.add_argument('--percolate', action='store_true',
                   help='Run model.percolate() before compaction to propagate dead channels.')
    p.add_argument('--checkpoint', default=None,
                   help='Load trained weights (incl. masks) so the topology is the real one.')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = p.parse_args()

    device = torch.device(args.device)
    meta = DATASET_META[args.dataset]
    num_classes, input_hw = meta['num_classes'], meta['input_hw']

    results = []
    if args.preset:
        ov = _apply_typed_overrides(args.preset, parse_overrides(args.override))
        results.append(run_one(args.label or args.preset, args.preset, ov,
                               num_classes, input_hw, args, device))
    else:
        if not args.arch:
            p.error('Provide either --preset or --arch.')
        for mode in [m.strip() for m in args.modes.split(',') if m.strip()]:
            if mode not in MODE_SPECS:
                raise ValueError(f'Unknown mode {mode!r}; choose among {list(MODE_SPECS)}')
            suffix, ov = MODE_SPECS[mode]
            preset_name = f'{args.arch}-{args.dataset}-{suffix}'
            results.append(run_one(mode, preset_name, dict(ov),
                                   num_classes, input_hw, args, device))

    print_table(results, args)


if __name__ == '__main__':
    main()
