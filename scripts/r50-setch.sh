#!/usr/bin/env bash
python preset.py res50-tiny-set --gpus 345 --tag r50-tiny-setch --override num_processes=3 link_update_ratio=0.05
python preset.py res50-cifar10-set --gpus 345 --tag r50-c10-setch --override num_processes=3 link_update_ratio=0.05
python preset.py res50-cifar100-set --gpus 345 --tag r50-c100-setch --override num_processes=3 link_update_ratio=0.05
