source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /amax/hanming/cloned_env
export DISK_BASE=/amax/hanming
export CKPT_DIR='.'

# python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.5_lora_lossalign_rank=4_weight=0.5_actication=Non_fixsparsity=0.7125" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=4 lora_loss_alignment=True num_processes=3 sparsity=0.7125
python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.05_lora_lossalign_rank=4_weight=0.5_actication=None_fixsparsity=0.7125" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=4 lora_loss_alignment=True num_processes=3 link_update_ratio=0.05 sparsity=0.7125

# python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.5_lora_lossalign_rank=4_weight=0.5_actication=silu_fixsparsity=0.7125" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=4 lora_loss_alignment=True lora_activation='silu' num_processes=3 sparsity=0.7125
python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.05_lora_lossalign_rank=4_weight=0.5_actication=silu_fixsparsity=0.7125" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=4 lora_loss_alignment=True lora_activation='silu' num_processes=3 link_update_ratio=0.05 sparsity=0.7125

 

# python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.5_lora_lossalign_rank=2_weight=0.5_actication=None_fixsparsity=0.7062" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=2 lora_loss_alignment=True num_processes=3 sparsity=0.7062
python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.05_lora_lossalign_rank=2_weight=0.5_actication=None_fixsparsity=0.7062" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=2 lora_loss_alignment=True num_processes=3 link_update_ratio=0.05 sparsity=0.7062



# python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.5_lora_lossalign_rank=2_weight=0.5_actication=silu_fixsparsity=0.7062" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=2 lora_loss_alignment=True lora_activation='silu' num_processes=3 sparsity=0.7062
python preset.py res18-cifar100-chtss --gpus 378 --tag "channel_update=0.05_lora_lossalign_rank=2_weight=0.5_actication=silu_fixsparsity=0.7062" --override use_lora=True lora_align_loss_weight=0.5 lora_hiddensize=2 lora_loss_alignment=True lora_activation='silu' num_processes=3 link_update_ratio=0.05 sparsity=0.7062
