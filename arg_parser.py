import argparse
from dataclasses import dataclass, fields


@dataclass
class Args:
    # Sparsity parameters
    sparsity: float             # Required
    mlp_sparsity: float         # MLP sparsity parameter
    link_update_ratio: float
    remove_method: str
    mwm_option: str             # Magnitude-with-momentum removal scoring variant
    ds_option: str              # Dataset / downstream scheduling option string
    mwm_duration: int
    regrow_method: str
    ch_method: str              # Cannistraci-Hebb method variant
    evolve_es: float

    soft: bool                  # Whether to use soft removal and regrowth, as in CHTs
    delta: float                # Delta parameter for CHT training
    delta_max: float            # Maximum delta value
    delta_d: float              # Delta increment step
    delta_remove: float         # Delta parameter for removal in CHT training

    use_ss: bool                # Whether to use CHTss
    ss_sparsity_initial: float  # Initial CHTss sparsity value
    ss_k: int                   # CHTss k parameter
    ss_duration: int            # CHTss duration parameter

    init_method: str            # Mask initialization method
    dnm_param: str              # DNM search parameters string

    percolation: bool           # Whether to enable percolation-related behavior
    use_glia: bool
    glia_hiddensize: int
    glia_nonlinear: str
    glia_pooling_type: str
    

    use_lora: bool
    lora_hiddensize: int
    lora_loss_alignment: bool
    lora_align_loss_weight: float
    lora_activation: str

    # Standard SE (input-oriented) contextual modulation baseline
    use_se: bool
    se_reduction: int
    se_hiddensize: int

    # Fixed-topology retrain: load masks from a trained checkpoint, reinit weights
    topology_ckpt: str

    # Optimizer behavior when masks change
    # '' (default): keep optimizer as-is
    # 'reset': re-create optimizer when masks change
    # 'mask': apply mask behavior to optimizer state (if implemented)
    optimizer_behavior: str
    mask_grad: bool             # Whether to apply gradient mask
    
    # Task parameters
    model_type: str             # Required
    dataset: str                # Required
    
    # Training parameters
    num_epochs: int
    optimizer: str
    learning_rate: float
    batch_size: int
    weight_decay: float
    dropout: float
    
    # Experiment parameters
    num_processes: int
    seed: int
    gpus: str            # GPU devices string like "0123"
    checkpoint: str  # Path to checkpoint file for resuming training
    tag: str  # Tag to use as prefix for checkpoint folder name
    
    # Mixed Precision Training parameters
    use_amp: bool  # Whether to use Automatic Mixed Precision training
    regrow_zero: bool  # Whether to zero regrown links outside last removed set

    distributed: bool
    glia_learning_rate: float | None = None
    
    
    @classmethod
    def from_namespace(cls, args: argparse.Namespace) -> 'Args':
        """Create Args instance from argparse.Namespace"""
        kwargs = {f.name: getattr(args, f.name) for f in fields(cls)}
        return cls(**kwargs)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description='CHT-CNN Training Parameter Parser',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    # Sparsity parameters
    sparsity_group = parser.add_argument_group('Sparsity Parameters')
    sparsity_group.add_argument(
        '--sparsity', 
        type=float,
        help='Network sparsity [0, 1)'
    )
    sparsity_group.add_argument(
        '--mlp_sparsity', 
        type=float, 
        default=0.,
        help='MLP sparsity parameter'
    )
    sparsity_group.add_argument(
        '--link_update_ratio', 
        type=float, 
        default=0.,
        help='Link update ratio [0, 1)'
    )
    sparsity_group.add_argument(
        '--remove_method', 
        type=str,
        default='wm',
        help='Link removal method'
    )
    sparsity_group.add_argument(
        '--mwm_option',
        type=str,
        default='norm_linear_10',
        help="Scoring option when remove_method is 'mwm'"
    )
    sparsity_group.add_argument(
        '--ds_option',
        type=str,
        default='',
        help='Degree sum option'
    )
    sparsity_group.add_argument(
        '--mwm_duration',
        type=int,
        default=10,
        help='Duration used by mwm scheduling options'
    )
    sparsity_group.add_argument(
        '--regrow_method', 
        type=str,
        default='rand',
        help='Link regrowth method'
    )
    sparsity_group.add_argument(
        '--regrow_zero',
        action='store_true',
        help='Zero weights when regrowth links are not from the last removed set'
    )
    sparsity_group.add_argument(
        '--evolve_es',
        type=float,
        default=0.,
        help='Evolution early stop ratio'
    )

    sparsity_group.add_argument(
        '--soft', 
        action='store_true',
        help='Whether to use soft removal and regrowth, as in CHTs'
    )
    sparsity_group.add_argument(
        '--delta', 
        type=float, 
        default=0.5,
        help='Delta parameter for CHT training'
    )
    sparsity_group.add_argument(
        '--delta_max', 
        type=float, 
        default=0.75,
        help='Maximum delta value'
    )
    sparsity_group.add_argument(
        '--delta_d', 
        type=float, 
        default=0.01,
        help='Delta increment step'
    )
    sparsity_group.add_argument(
        '--delta_remove', 
        type=float, 
        default=1.0,
        help='Delta parameter for removal in CHT training'
    )
    sparsity_group.add_argument(
        '--ch_method',
        type=str,
        default='CH3',
        help='Cannistraci-Hebb method variant'
    )
    sparsity_group.add_argument(
        '--use_ss',
        action='store_true',
        help='Whether to use structured sparsity'
    )
    sparsity_group.add_argument(
        '--ss_sparsity_initial',
        type=float,
        default=0.2,
        help='Initial CHTss sparsity value'
    )
    sparsity_group.add_argument(
        '--ss_k',
        type=int,
        default=1,
        help='CHTss k parameter'
    )
    sparsity_group.add_argument(
        '--ss_duration',
        type=int,
        default=150,
        help='CHTss duration parameter'
    )

    sparsity_group.add_argument(
        '--init_method',
        type=str,
        default='rand',
        help='Mask initialization method'
    )
    sparsity_group.add_argument(
        '--dnm_param',
        type=str,
        default='',
        help='DNM variable parameters for search, e.g. degree_dist=spatial_gaussian,M_dist=fixed'
    )
    sparsity_group.add_argument(
        '--percolation',
        action='store_true',
        help='Enable percolation-related behavior'
    )
    sparsity_group.add_argument(
        '--use_glia',
        action='store_true',
        help='Enable glia contextual modulation'
    )
    sparsity_group.add_argument(
        '--glia_hiddensize',
        type=int,
        default=0,
        help='Hidden size for glia MLP'
    )
    sparsity_group.add_argument(
        '--glia_nonlinear',
        type=str,
        default='sigmoid',
        help='Nonlinearity type used in glia branch'
    )
    sparsity_group.add_argument(
        '--glia_pooling_type',
        type=str,
        default=None,
        help="Pooling type for glia input: None, 'avg', or 'max'"
    )
    sparsity_group.add_argument(
        '--glia_learning_rate',
        type=float,
        default=None,
        help='Separate learning rate for GLIA module. If None, uses global learning_rate'
    )

    sparsity_group.add_argument(
        '--use_lora',
        action='store_true',
        help='Enable lora sum contextual modulation'
    )
    sparsity_group.add_argument(
        '--lora_activation',
        type=str,
        default=None,
        help='Nonlinearity type used in lora branch'
    )
    sparsity_group.add_argument(
        '--lora_hiddensize',
        type=int,
        default=0,
        help='Hidden size for lora sum MLP'
    )
    sparsity_group.add_argument(
        '--lora_loss_alignment',
        action='store_true',
        help='Enable loss alignment for lora sum contextual modulation'
    )
    sparsity_group.add_argument(
        '--lora_align_loss_weight',
        type=float,
        default=0.0,
        help='Weight for loss alignment in lora sum contextual modulation'
    )

    sparsity_group.add_argument(
        '--use_se',
        action='store_true',
        help='Enable standard SE (input-oriented) channel modulation baseline'
    )
    sparsity_group.add_argument(
        '--se_reduction',
        type=int,
        default=16,
        help='Reduction ratio for SE bottleneck (hidden = c_in // se_reduction)'
    )
    sparsity_group.add_argument(
        '--se_hiddensize',
        type=int,
        default=0,
        help='If >0, fix SE bottleneck width directly (iso-hidden comparison with glia); overrides se_reduction'
    )
    sparsity_group.add_argument(
        '--topology_ckpt',
        type=str,
        default='',
        help='Path to a trained checkpoint (resume.pth). If set, load its Conv2d_CHT masks '
             '(topology) into a freshly-initialized model, freeze the topology, and retrain. '
             'Use together with link_update_ratio=0 use_ss=False.'
    )

    # Task parameters
    task_group = parser.add_argument_group('Task Parameters')
    task_group.add_argument(
        '--model_type', 
        type=str, 
        help='Model type'
    )
    task_group.add_argument(
        '--dataset', 
        type=str,
        help='Dataset name'
    )
    
    # Training parameters
    training_group = parser.add_argument_group('Training Parameters')
    training_group.add_argument(
        '--num_epochs', 
        type=int, 
        default=30,
        help='Number of training epochs'
    )
    training_group.add_argument(
        '--optimizer',
        type=str,
        default='sgd',
        help='Optimizer type'
    )
    training_group.add_argument(
        '--learning_rate', 
        type=float, 
        default=0.001,
        help='Learning rate'
    )
    training_group.add_argument(
        '--batch_size', 
        type=int, 
        default=64,
        help='Batch size'
    )
    training_group.add_argument(
        '--weight_decay', 
        type=float, 
        default=5e-4,
        help='Weight decay'
    )
    training_group.add_argument(
        '--dropout',
        type=float,
        default=0.5,
        help='Dropout rate'
    )
    
    # Experiment parameters
    experiment_group = parser.add_argument_group('Experiment Parameters')
    experiment_group.add_argument(
        '--num_processes', 
        type=int, 
        default=1,
        help='Number of processes for multi-process experiments (1 for single process, >1 for multi-process)'
    )
    experiment_group.add_argument(
        '--seed', 
        type=int, 
        default=15,
        help='Random seed'
    )
    experiment_group.add_argument(
        '--optimizer_behavior',
        type=str,
        default='',
        choices=['', 'reset', 'mask'],
        help="Optimizer behavior: '' (default), 'reset', or 'mask'"
    )
    experiment_group.add_argument(
        '--mask_grad',
        action='store_true',
        help='Whether to apply gradient mask'
    )
    experiment_group.add_argument(
        '--gpus', 
        type=str, 
        default='',
        help='GPU devices string like "0123" for available GPUs, default to all GPUs'
    )

    experiment_group.add_argument(
        '--distributed',
        action='store_true',
        help='Enable DistributedDataParallel (DDP) training via torchrun'
    )

    
    # Checkpoint parameters
    checkpoint_group = parser.add_argument_group('Checkpoint Parameters')
    checkpoint_group.add_argument(
        '--checkpoint',
        type=str,
        default='',
        help='Path to checkpoint file for resuming training'
    )
    checkpoint_group.add_argument(
        '--tag',
        type=str,
        default='',
        help='Tag to use as prefix for checkpoint folder name'
    )
    
    # Mixed Precision Training parameters
    amp_group = parser.add_argument_group('Mixed Precision Training Parameters')
    amp_group.add_argument(
        '--use_amp',
        action='store_true',
        help='Enable Automatic Mixed Precision (AMP) training for faster training and reduced memory usage'
    )
    
    return parser


def parse_args() -> Args:
    parser = create_parser()
    
    parsed_args = parser.parse_args()

    args = Args.from_namespace(parsed_args)
    
    return args
