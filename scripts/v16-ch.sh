#!/usr/bin/env bash
python preset.py vgg16-tiny-chtss --gpus 012 --tag v16-tiny-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
python preset.py vgg16-cifar10-chtss --gpus 012 --tag v16-c10-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
python preset.py vgg16-cifar100-chtss --gpus 012 --tag v16-c100-ch --override num_processes=3 link_update_ratio=0.05 use_glia=True glia_hiddensize=4 glia_nonlinear=learnable_sigmoid glia_pooling_type=avg
