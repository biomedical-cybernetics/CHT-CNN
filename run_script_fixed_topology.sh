# Experiment 2: keep the learned topology (masks), reinitialize the active
# weights, freeze the topology, and retrain from scratch. Compare the final
# accuracy against the ORIGINAL trained checkpoint.
#
# Fill in TOPO_CKPT with the resume.pth of the model whose topology you want to keep.
# Keep the SAME architecture overrides (glia/sparsity) as the original run so the
# only difference is: weights reinitialized + topology frozen.

# source /opt/anaconda3/etc/profile.d/conda.sh
# conda activate /amax/hanming/cloned_env
# export DISK_BASE=/amax/hanming
export DISK_BASE='../..'
export CKPT_DIR='.'

# >>> point this to the trained checkpoint whose topology you keep <<<
TOPO_CKPT="./checkpoints/<the-trained-run-folder>/resume.pth"

for network in 'vgg16'
do
for dataset in 'in100'
do
python preset.py $network-$dataset-chtss --gpus 01 \
    --tag "$network-$dataset-fixedtopo-reinit_rank=4" \
    --override use_glia=True glia_hiddensize=4 glia_nonlinear='learnable_sigmoid' glia_pooling_type='avg' \
               sparsity=0.703 link_update_ratio=0 use_ss=False \
               topology_ckpt="$TOPO_CKPT" \
               num_processes=1 distributed=True
done
done
