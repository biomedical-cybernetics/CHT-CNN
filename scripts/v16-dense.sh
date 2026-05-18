#!/usr/bin/env bash
python preset.py vgg16-tiny-chtss --gpus 345 --tag v16-tiny-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py vgg16-cifar10-chtss --gpus 345 --tag v16-c10-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py vgg16-cifar100-chtss --gpus 345 --tag v16-c100-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
