# source /opt/anaconda3/etc/profile.d/conda.sh
# conda activate /amax/hanming/cloned_env
# export DISK_BASE=/amax/hanming
export DISK_BASE='../..'
export CKPT_DIR='.'

# # original CHTss(CM)
# python preset.py res18-cifar100-chtss --gpus 012 --tag "channel_update=0.05_glia_rank=4_pool=avg_fixsparsity=0.703" --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.703  link_update_ratio=0.05 num_processes=3
# python preset.py res18-cifar100-chtss --gpus 012 --tag "channel_update=0.05_glia_rank=2_pool=avg_fixsparsity=0.7015" --override use_glia=True glia_hiddensize=2 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' sparsity=0.7015  link_update_ratio=0.05 num_processes=3

# CHTss(CM), delta2=0, 0.5, 1
for network in 'vgg16' 'res18' 'res50'
do
for dataset in 'in100'
do
for seed in 15 16 17
do
python preset.py $network-$dataset-chtss --gpus 01 --tag "$network-$dataset-dense" --override  num_processes=1 distributed=True  sparsity=0.0 link_update_ratio=0.0 seed=$seed
done
done
done



# for network in 'vgg16'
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

