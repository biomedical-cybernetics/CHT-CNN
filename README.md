# Channel-Based CHT-Conv

## Dependencies

- `python = 3.13.3`
- Install PyTorch from https://pytorch.org/get-started/
- `pip install tqdm scipy`

Set where the datasets and checkpoints will be saved with `DISK_BASE` env variable, e.g.
- `export DISK_BASE=/amax/hanming`


## Usage

Using presets from `preset.py`

```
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
```

### Workflow

- `preset.py` is the entry point. It loads a preset, merges CLI overrides, and builds experiment configs.
- `experiments.py` starts one or multiple `trainer.py` processes (controlled by `--num_processes`) to execute training jobs.
- After all trainers finish, experiment results are collected and aggregated into final outputs by `experiments.py`.

### Parameters (`arg_parser.py`)

`preset.py` eventually passes arguments into the parser defined in `arg_parser.py`.

#### 1) Task Parameters

- `--model_type <str>`: Model type.
- `--dataset <str>`: Dataset name.

#### 2) Training Parameters

- `--num_epochs <int>`: Number of training epochs. Default: `30`.
- `--optimizer <str>`: Optimizer type. Default: `'sgd'`.
- `--learning_rate <float>`: Learning rate. Default: `0.001`.
- `--batch_size <int>`: Batch size. Default: `64`.
- `--weight_decay <float>`: Weight decay. Default: `5e-4`.
- `--dropout <float>`: Dropout rate. Default: `0.5`.

#### 3) Experiment Parameters

- `--num_processes <int>`: Number of processes for experiments. Default: `1`.
- `--seed <int>`: Random seed. Default: `15`.
- `--gpus <str>`: GPU devices string, e.g. `0123`.

#### 4) Basic Sparsity Parameters

- `--sparsity <float>`: Network sparsity in `[0, 1)`.
- `--mlp_sparsity <float>`: MLP sparsity parameter. Default: `0.0`.
- `--link_update_ratio <float>`: Link update ratio in `[0, 1)`. Default: `0.0`.
- `--remove_method <str>`: Link removal method. Default: `'wm'`.
- `--regrow_method <str>`: Link regrowth method. Default: `'rand'`.
- `--ch_method <str>`: Cannistraci-Hebb method variant. Default: `'CH3'`.

#### 5) CHTs Parameters

- `--soft`: Use soft removal and regrowth as in CHTs (`store_true` flag).
- `--delta <float>`: Delta parameter for regrowth. Default: `0.5`.
- `--delta_max <float>`: Maximum delta for regrowth. Default: `0.75`.
- `--delta_d <float>`: Delta increment step. Default: `0.01`.
- `--delta_remove <float>`: Delta parameter for link removal in CHTs training. Default: `1.0`.

#### 6) CHTss Parameters

- `--use_ss`: Enable CHTss (`store_true` flag).
- `--ss_sparsity_initial <float>`: Initial sparsity value. Default: `0.2`.
- `--ss_k <int>`: `k` parameter in the CHTss equation. Default: `1`.
- `--ss_duration <int>`: Num of epochs when sparsity stop changing. Default: `150`.

#### 7) Options under Testing

- `--init_method <str>`: Mask initialization method. Default: `'rand'`.
- `--dnm_param <str>`: DNM search parameter string. Example: `degree_dist=spatial_gaussian,M_dist=fixed`. Default: `''`.
- `--percolation`: Enable chained-percolation behavior (`store_true` flag).
- `--optimizer_behavior <str>`: Optimizer behavior w.r.t. momentum after evolution. Choices: `''`, `'reset'`, `'mask'`. Default: `''`.
- `--mask_grad`: Apply gradient mask for Muon (`store_true` flag).



