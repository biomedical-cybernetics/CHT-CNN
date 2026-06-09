source /opt/anaconda3/etc/profile.d/conda.sh
conda activate /amax/hanming/cloned_env
# export DISK_BASE=/amax/hanming
export DISK_BASE=/amax/wuwenjing
export CKPT_DIR='.'

# # original CHTss(CM)
for network in 'vgg16'
do
for dataset in 'cifar10'
do
# for network in 'vgg16' 'res18' 'res50'
# do
# for dataset in 'cifar10' 'cifar100' 'tiny'
# do
for glia_lr in 0.2 0.05
do
python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_gradelta2_glia_lr=$glia_lr" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3 glia_learning_rate=$glia_lr
# python preset.py res18-cifar100-chtss --gpus 012 --tag "channel_update=0.05_glia_rank=2_pool=avg_fixsparsity=0.7015" --override use_glia=True glia_hiddensize=2 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.7015  link_update_ratio=0.05 num_processes=3
done
done
done

# CHTss(CM), delta2=0, 0.5, 1
# for network in 'res50'
# do
# for dataset in 'tiny'
# do
# for delta in 0
# do
# python preset.py $network-$dataset-chtss --gpus 458 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_fixdelta2=$delta" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3 delta_d=0 delta=$delta delta_max=$delta
# done
# done
# done

# for network in 'vgg16' 'res18' 'res50'
# do
# for dataset in 'cifar10' 'cifar100' 'tiny'
# do
# for delta in 0 0.5 1
# do
# python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chtss(cm)_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703_fixdelta2=$delta" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3 delta_d=0 delta=$delta delta_max=$delta
# done
# done
# done

# # CHTs(C), delta2=0, 0.5, 1, 0.25-0.75
# for network in 'res18' 'res50' 'vgg'
# do
# for dataset in 'cifar10' 'cifar100' 'tiny'
# do
# python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chts(c)_update=0.05_gradelta2" --override link_update_ratio=0.05 num_processes=3 use_ss=False
# for delta in 0 0.5 1
# do
# python preset.py $network-$dataset-chtss --gpus 012 --tag "$network-$dataset-chts(c)_update=0.05_fixdelta2=$delta" --override link_update_ratio=0.05 num_processes=3 delta_d=0 delta=$delta delta_max=$delta use_ss=False
# done
# done
# done

