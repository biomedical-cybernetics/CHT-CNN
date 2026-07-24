#!/usr/bin/env bash
# SE (standard Squeeze-and-Excitation, input-oriented modulation) baseline.
# Mirrors scripts/r18-ch.sh (glia, output-oriented) with iso-hidden width=4.
python preset.py res18-tiny-chtss --gpus 012 --tag r18-tiny-se --override num_processes=3 link_update_ratio=0.05 use_se=True se_hiddensize=4
python preset.py res18-cifar10-chtss --gpus 012 --tag r18-c10-se --override num_processes=3 link_update_ratio=0.05 use_se=True se_hiddensize=4
python preset.py res18-cifar100-chtss --gpus 012 --tag r18-c100-se --override num_processes=3 link_update_ratio=0.05 use_se=True se_hiddensize=4
