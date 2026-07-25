#!/usr/bin/env python3
"""Batch topological-measure export over a checkpoint tree.

Scans <ckpt_root> for subfolders whose name contains a token like
    (v16|r18|r50)-(c10|c100|tiny)-ch
(e.g. "05061049_r50-c10-ch_(95.36)"), and runs
analysis/export_topology_mats.py on every "process*-best-acc.pth" inside them,
writing one .mat per checkpoint file.

Examples:
    # everything, per-layer + global graph
    python analysis/batch_topology.py --ckpt_root /mnt/ssd/hanming/neurips_checkpoints/ch/checkpoints

    # only r18 runs, dry-run first to see what would be executed
    python analysis/batch_topology.py --ckpt_root <root> --filter r18 --dry_run
"""
import argparse
import glob
import os
import re
import subprocess
import sys

ARCH_RE = re.compile(r'(v16|r18|r50)-(c10|c100|tiny)-ch')


def main():
    ap = argparse.ArgumentParser(description='Batch topology export over matching checkpoint subdirs')
    ap.add_argument('--ckpt_root', required=True, help='Root dir that contains the run subfolders')
    ap.add_argument('--out_dir', default='./analysis/topology', help='Where to write .mat files')
    ap.add_argument('--pattern', default='process*-best-acc.pth',
                    help='Checkpoint filename glob inside each subdir')
    ap.add_argument('--filter', default='',
                    help='Extra substring that the subdir name must contain (e.g. r18, c10, tiny)')
    ap.add_argument('--no_global', action='store_true', help='Per-layer only (skip the --global graph)')
    ap.add_argument('--dry_run', action='store_true', help='Only print the commands, do not run')
    args = ap.parse_args()

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    exporter = os.path.join(repo_root, 'analysis', 'export_topology_mats.py')
    os.makedirs(args.out_dir, exist_ok=True)

    subdirs = sorted(d for d in glob.glob(os.path.join(args.ckpt_root, '*')) if os.path.isdir(d))
    n_run, n_dir = 0, 0
    for d in subdirs:
        name = os.path.basename(d)
        if not ARCH_RE.search(name):
            continue
        if args.filter and args.filter not in name:
            continue
        pths = sorted(glob.glob(os.path.join(d, args.pattern)))
        if not pths:
            print(f'[skip] no "{args.pattern}" in {name}')
            continue
        n_dir += 1
        for pth in pths:
            proc = os.path.splitext(os.path.basename(pth))[0]           # process0-best-acc
            safe = re.sub(r'[^A-Za-z0-9_.-]', '', name)
            out = os.path.join(args.out_dir, f'{safe}__{proc}.mat')
            cmd = [sys.executable, exporter, '--ckpt', pth, '--out', out]
            if not args.no_global:
                cmd.append('--global')
            print('[run]', ' '.join(cmd))
            if not args.dry_run:
                subprocess.run(cmd, cwd=repo_root, check=False)
            n_run += 1

    print(f'\n[done] {n_dir} subdir(s), {n_run} checkpoint file(s) '
          f'{"(dry-run)" if args.dry_run else "processed"}. Output -> {args.out_dir}')


if __name__ == '__main__':
    main()
