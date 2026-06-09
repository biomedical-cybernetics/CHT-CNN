source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /amax/hanming/cloned_env
# export DISK_BASE=/amax/hanming
export DISK_BASE=/amax/wuwenjing
export CKPT_DIR='.'

# # original CHTss(CM)
# python preset.py res18-cifar100-chtss --gpus 012 --tag "channel_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3
# python preset.py res18-cifar100-chtss --gpus 012 --tag "channel_update=0.05_glia_rank=2_pool=avg_fixsparsity=0.7015" --override use_glia=True glia_hiddensize=2 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.7015  link_update_ratio=0.05 num_processes=3

# CHTss(CM), delta2=0, 0.5, 1
# for network in 'res18' 'res50' 'vgg'
# do
# for dataset in 'cifar10' 'cifar100' 'tiny'
# do
# python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_graddelta2_0_0.5" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3  delta=0 delta_max=0.5
# done
# done

for network in 'res50'
do
for dataset in 'tiny'
do
python preset.py $network-$dataset-chtss --gpus 458 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_graddelta2_0_0.5" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3  delta=0 delta_max=0.5
done
done

for network in 'vgg16'
do
for dataset in 'cifar10' 'cifar100' 'tiny'
do
python preset.py $network-$dataset-chtss --gpus 458 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_graddelta2_0_0.5" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3  delta=0 delta_max=0.5
done
done



