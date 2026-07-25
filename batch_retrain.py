#!/usr/bin/env python3
"""Batch fixed-topology retrain over a checkpoint tree.

For every subfolder whose name contains  (v16|r18|r50)-(c10|c100|tiny)-ch
(e.g. "05061049_r50-c10-ch_(95.36)"), infer the preset and launch preset.py
once per "process*-best-acc.pth", loading that checkpoint's topology
(topology_ckpt=...), freezing it (link_update_ratio=0 use_ss=False) and
reinitializing the weights. Runs sequentially so GPUs are not oversubscribed.

Examples:
    python batch_retrain.py --ckpt_root /mnt/ssd/hanming/neurips_checkpoints/ch/checkpoints --gpus 01
    python batch_retrain.py --ckpt_root <root> --filter r18-c10 --dry_run
"""
import argparse
import glob
import os
import re
import subprocess
import sys

ARCH_RE = re.compile(r'(v16|r18|r50)-(c10|c100|tiny)-ch')
ARCH_MAP = {'v16': 'vgg16', 'r18': 'res18', 'r50': 'res50'}
DATA_MAP = {'c10': 'cifar10', 'c100': 'cifar100', 'tiny': 'tiny'}


def main():
    ap = argparse.ArgumentParser(description='Batch fixed-topology retrain over matching checkpoint subdirs')
    ap.add_argument('--ckpt_root', required=True, help='Root dir that contains the run subfolders')
    ap.add_argument('--gpus', default='01', help='GPU string passed to preset.py (len => nproc for distributed)')
    ap.add_argument('--pattern', default='process*-best-acc.pth', help='Checkpoint filename glob inside each subdir')
    ap.add_argument('--filter', default='', help='Extra substring the subdir name must contain (e.g. r18-c10)')
    ap.add_argument('--glia_rank', type=int, default=4, help='glia_hiddensize used by the "-ch" runs (default 4)')
    ap.add_argument('--sparsity', type=float, default=0.703, help='sparsity override (mask is overwritten anyway)')
    ap.add_argument('--no_glia', action='store_true', help='Retrain without glia (pure conv-topology test)')
    ap.add_argument('--no_distributed', action='store_true', help='Run single-process instead of torchrun')
    ap.add_argument('--base_seed', type=int, default=15, help='seed for process0; +1 per subsequent file')
    ap.add_argument('--dry_run', action='store_true', help='Only print the commands, do not run')
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.abspath(__file__))
    subdirs = sorted(d for d in glob.glob(os.path.join(args.ckpt_root, '*')) if os.path.isdir(d))
    n = 0
    for d in subdirs:
        name = os.path.basename(d)
        m = ARCH_RE.search(name)
        if not m:
            continue
        if args.filter and args.filter not in name:
            continue
        arch = ARCH_MAP[m.group(1)]
        dataset = DATA_MAP[m.group(2)]
        preset = f'{arch}-{dataset}-chtss'
        pths = sorted(glob.glob(os.path.join(d, args.pattern)))
        if not pths:
            print(f'[skip] no "{args.pattern}" in {name}')
            continue
        safe = re.sub(r'[^A-Za-z0-9_.-]', '', name)
        for i, pth in enumerate(pths):
            seed = args.base_seed + i
            tag = f'fixedtopo-reinit_{safe}_seed{seed}'
            override = [
                f'sparsity={args.sparsity}',
                'link_update_ratio=0',
                'use_ss=False',
                f'topology_ckpt={pth}',
                'num_processes=1',
                f'seed={seed}',
            ]
            if not args.no_glia:
                override += ['use_glia=True', f'glia_hiddensize={args.glia_rank}',
                             'glia_nonlinear=learnable_sigmoid', 'glia_pooling_type=avg']
            if not args.no_distributed:
                override.append('distributed=True')

            cmd = [sys.executable, 'preset.py', preset, '--gpus', args.gpus,
                   '--tag', tag, '--override'] + override
            print('[run]', ' '.join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, cwd=repo_root, check=False)
            n += 1

    print(f'\n[done] {"would launch" if args.dry_run else "launched"} {n} retrain run(s).')


if __name__ == '__main__':
    main()
