#!/usr/bin/env bash
python preset.py res50-tiny-chtss --gpus 345 --tag r50-tiny-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
python preset.py res50-cifar10-chtss --gpus 345 --tag r50-c10-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
python preset.py res50-cifar100-chtss --gpus 345 --tag r50-c100-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
