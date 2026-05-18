#!/usr/bin/env bash
python preset.py vgg16-tiny-set --gpus 012 --tag v16-tiny-setch --override num_processes=3 link_update_ratio=0.05
python preset.py vgg16-cifar10-set --gpus 012 --tag v16-c10-setch --override num_processes=3 link_update_ratio=0.05
python preset.py vgg16-cifar100-set --gpus 012 --tag v16-c100-setch --override num_processes=3 link_update_ratio=0.05
