#!/usr/bin/env bash
python preset.py res50-tiny-chtss --gpus 012 --tag r50-tiny-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py res50-cifar10-chtss --gpus 012 --tag r50-c10-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py res50-cifar100-chtss --gpus 012 --tag r50-c100-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
