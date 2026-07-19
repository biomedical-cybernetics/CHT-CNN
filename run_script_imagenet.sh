# source /opt/anaconda3/etc/profile.d/conda.sh
# conda activate /mnt/ssd/hanming/cloned_env
# export DISK_BASE=/amax/hanming
export DISK_BASE=/mnt/ssd/hanming
export CKPT_DIR='.'

# # original CHTss(CM)
for network in 'res50'
do
for dataset in 'imagenet'
do
# 低精度(混合精度 AMP)训练开关：1=开启, 0=关闭（默认关闭，需要时改成 1）
USE_AMP=0
AMP_OVERRIDE=""
if [ "$USE_AMP" = "1" ]; then AMP_OVERRIDE="use_amp=True"; fi
# python preset.py $network-$dataset-chtss --gpus 4 --tag "$network-$dataset-dense" --override num_processes=1 sparsity=0.0 link_update_ratio=0.0
python preset.py $network-$dataset-chtss --gpus 01234678 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_3_8gpu" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=1 distributed=True $AMP_OVERRIDE
# python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=2_pool=avg_fixsparsity=0.7015" --override use_glia=True glia_hiddensize=2 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.7015  link_update_ratio=0.05 num_processes=3
done
done



