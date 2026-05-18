#!/usr/bin/env bash
python preset.py res18-tiny-chtss --gpus 01 --tag r18-tiny-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py res18-cifar10-chtss --gpus 10 --tag r18-c10-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
python preset.py res18-cifar100-chtss --gpus 10 --tag r18-c100-dense --override num_processes=3 sparsity=0.0 link_update_ratio=0.0
