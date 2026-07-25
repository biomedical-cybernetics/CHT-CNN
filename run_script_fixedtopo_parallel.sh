#!/usr/bin/env bash
# Fixed-topology retrain, ONE model group per GPU, running in PARALLEL.
#
# Mechanism:
#   Each batch_retrain.py invocation uses --no_distributed (=> num_processes=1,
#   non-torchrun). In that mode trainer.py picks gpu_devices[0], i.e. the single
#   GPU passed via --gpus. So one invocation is pinned to exactly one GPU and
#   runs its matched checkpoints sequentially on that card. We launch several
#   invocations in the background (&) with different --filter + --gpus so that
#   different model groups train concurrently on different GPUs.
#
# Folder-name tokens understood by batch_retrain.py's --filter:
#   arch: v16 | r18 | r50      data: c10 | c100 | tiny
#   e.g. filters: r18-c10 , r50-tiny , v16-c100 , or just r18 / c100 ...

set -u

# source /opt/anaconda3/etc/profile.d/conda.sh
# conda activate /amax/hanming/cloned_env
export DISK_BASE='../..'
export CKPT_DIR='.'

CKPT_ROOT="./checkpoints"                 # <-- root dir holding the run subfolders
LOG_DIR="./retrain_logs"; mkdir -p "$LOG_DIR"

# Map each --filter to a single GPU id (one group per card). Edit freely.
declare -A JOBS=(
  ["r18-c10"]=0
  ["r18-c100"]=1
  ["r50-c10"]=2
  ["v16-c100"]=3
)

# Extra options passed to every job (uncomment as needed):
#   --no_glia          retrain without glia (pure conv-topology test)
#   --sparsity 0.703   sparsity override (mask is overwritten anyway)
#   --glia_rank 4      glia_hiddensize for the "-ch" runs
#   --dry_run          only print the commands
COMMON_OPTS=""

pids=()
for filt in "${!JOBS[@]}"; do
    gpu="${JOBS[$filt]}"
    echo "[launch] filter=$filt -> GPU $gpu"
    python batch_retrain.py \
        --ckpt_root "$CKPT_ROOT" \
        --filter "$filt" \
        --gpus "$gpu" \
        --no_distributed \
        $COMMON_OPTS \
        > "$LOG_DIR/retrain_${filt}_gpu${gpu}.log" 2>&1 &
    pids+=($!)
done

echo "[info] launched ${#pids[@]} parallel job(s); logs in $LOG_DIR/"
wait
echo "[done] all fixed-topology retrain jobs finished."
