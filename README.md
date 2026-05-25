# Channel-Based CHT-Conv

Channel-wise sparse convolution with Cannistraci–Hebb topology (CHT). Presets and CLI arguments are defined in `preset.py` and `arg_parser.py`.

## Dependencies

- `python = 3.13.3`
- Install PyTorch from https://pytorch.org/get-started/
- `pip install tqdm scipy`

Set where the datasets and checkpoints will be saved with `DISK_BASE` env variable, e.g.

```bash
export DISK_BASE=/amax/hanming
```

Optional: `CKPT_DIR` defaults to `.` if unset (`config.py`).

## Usage

Using presets from `preset.py`:

```bash
# --- CHTss ---
# <gpus>: GPU IDs to use, no separator between (e.g. 0123)
# <tag>: Name of checkpoint to be saved, better be unique
python preset.py res18-cifar100-chtss --gpus <gpus> --tag <tag>

# --- Override params ---
# After --override, use <param_name>=<param_value> to override default parameters from the preset
# For example, set the sparsity to 95% in CHTss:
python preset.py res18-cifar100-chtss --gpus <gpus> --tag <tag> --override sparsity=0.95

# --- CHTs ---
python preset.py res18-cifar100-chtss --gpus <gpus> --tag <tag> --override use_ss=False

# --- CHTs with chained-percolation ---
python preset.py res18-cifar100-chtss --gpus <gpus> --tag <tag> --override use_ss=False percolation=True

# --- List presets / valid override keys ---
python preset.py --list
python preset.py --list-params
```

### Workflow

- `preset.py` is the entry point. It loads a preset, merges CLI overrides, and builds experiment configs.
- `experiments.py` starts one or multiple `trainer.py` processes (controlled by `--num_processes`) to execute training jobs.
- After all trainers finish, experiment results are collected and aggregated into final outputs by `experiments.py`.

### Preset naming

| Suffix | Meaning |
|--------|---------|
| `-chtss` | CHT structured sparsity (`use_ss=True`) |
| `-set` | Channel-wise CHTs (`use_ss=False`, `soft=True`) |

Models: `res18`, `res50` × datasets: `cifar10`, `cifar100`, `tiny`. Run `python preset.py --list` for the full list.

### Parameters (`arg_parser.py`)

`preset.py` eventually passes arguments into the parser defined in `arg_parser.py`. Flags without a default are `store_true` (omit to leave off).

#### 1) Task Parameters

- `--model_type <str>`: Model type.
- `--dataset <str>`: Dataset name.

#### 2) Training Parameters

- `--num_epochs <int>`: Number of training epochs. Default: `30`.
- `--optimizer <str>`: Optimizer type. Default: `sgd`.
- `--learning_rate <float>`: Learning rate. Default: `0.001`.
- `--batch_size <int>`: Batch size. Default: `64`.
- `--weight_decay <float>`: Weight decay. Default: `5e-4`.
- `--dropout <float>`: Dropout rate. Default: `0.5`.

#### 3) Experiment Parameters

- `--num_processes <int>`: Number of processes for experiments. Default: `1`.
- `--seed <int>`: Random seed. Default: `15`.
- `--optimizer_behavior <str>`: Optimizer momentum behavior when masks change. Choices: `''`, `reset`, `mask`. Default: `''`.
- `--mask_grad`: Apply gradient mask (for Muon) (`store_true`).
- `--gpus <str>`: GPU devices string, e.g. `0123`. Default: `''` (all visible GPUs).

#### 4) Checkpoint Parameters

- `--checkpoint <str>`: Path to checkpoint for resume. Default: `''`.
- `--tag <str>`: Prefix for checkpoint folder name. Default: `''`.

#### 5) Mixed Precision

- `--use_amp`: Enable automatic mixed precision (`store_true`).

#### 6) Basic Sparsity Parameters

- `--sparsity <float>`: Network sparsity in `[0, 1)`.
- `--mlp_sparsity <float>`: MLP sparsity parameter. Default: `0.0`.
- `--link_update_ratio <float>`: Link update ratio in `[0, 1)`. Default: `0.0`.
- `--remove_method <str>`: Link removal method. Default: `wm`.
- `--mwm_option <str>`: Scoring option when `remove_method=mwm`. Default: `norm_linear_10`.
- `--mwm_duration <int>`: Duration for mwm scheduling options. Default: `10`.
- `--ds_option <str>`: Degree-sum option string. Default: `''`.
- `--regrow_method <str>`: Link regrowth method. Default: `rand`.
- `--regrow_zero`: Zero weights for newly regrown links (`store_true`).
- `--ch_method <str>`: Cannistraci–Hebb method variant. Default: `CH3`.
- `--evolve_es <float>`: Evolution early-stop ratio (0 disables). Default: `0.0`.

#### 7) CHTs Parameters

- `--soft`: Use soft removal and regrowth as in CHTs (`store_true`).
- `--delta <float>`: Delta parameter for regrowth. Default: `0.5`.
- `--delta_max <float>`: Maximum delta for regrowth. Default: `0.75`.
- `--delta_d <float>`: Delta increment step. Default: `0.01`.
- `--delta_remove <float>`: Delta parameter for link removal in CHTs training. Default: `1.0`.

#### 8) CHTss Parameters

- `--use_ss`: Enable CHTss (`store_true`).
- `--ss_sparsity_initial <float>`: Initial sparsity value. Default: `0.2`.
- `--ss_k <int>`: `k` parameter in the CHTss equation. Default: `1`.
- `--ss_duration <int>`: Num of epochs when sparsity stops changing. Default: `150`.

#### 9) Mask Init, DNM & Percolation

- `--init_method <str>`: Mask initialization method. Default: `rand`.
- `--dnm_param <str>`: DNM search parameter string. Example: `degree_dist=spatial_gaussian,M_dist=fixed`. Default: `''`.
- `--percolation`: Enable chained-percolation behavior (`store_true`).

#### 10) Glia & LoRA Context Modulation

- `--use_glia`: Enable glia contextual modulation (`store_true`).
- `--glia_hiddensize <int>`: Glia MLP hidden size. Default: `0`.
- `--glia_nonlinear <str>`: Glia nonlinearity. Default: `sigmoid`.
- `--glia_pooling_type <str>`: Glia input pooling: `None`, `avg`, or `max`. Default: `None`.
- `--use_lora`: Enable LoRA-sum contextual modulation (`store_true`).
- `--lora_hiddensize <int>`: LoRA MLP hidden size. Default: `0`.
- `--lora_activation <str>`: LoRA branch nonlinearity. Default: `None`.
- `--lora_loss_alignment`: Enable loss alignment for LoRA (`store_true`).
- `--lora_align_loss_weight <float>`: LoRA alignment loss weight. Default: `0.0`.
