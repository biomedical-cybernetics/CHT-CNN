#!/usr/bin/env bash
python preset.py res18-tiny-set --gpus 01 --tag r18-tiny-setch --override num_processes=3 link_update_ratio=0.05
python preset.py res18-cifar10-set --gpus 10 --tag r18-c10-setch --override num_processes=3 link_update_ratio=0.05
python preset.py res18-cifar100-set --gpus 10 --tag r18-c100-setch --override num_processes=3 link_update_ratio=0.05
