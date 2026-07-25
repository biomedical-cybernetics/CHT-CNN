#!/usr/bin/env python3
"""
CHT-CNN Training Preset Manager

This script manages preset configurations for training experiments, simplifying command line usage.
Users only need to specify preset name and a few variable parameters to run experiments.
Additional parameters can be overridden using --override 11flag.
"""
import tempfile
tempfile.tempdir = "./tmp"
import argparse
import os
import sys
import signal
import subprocess
from typing import Dict, Any
from dataclasses import fields
from arg_parser import Args


# Model-Dataset configs


# ------ ResNet-18 ------
RESNET18_CIFAR10_BASE = {
    'model_type': 'ResNet18',
    'dataset': 'CIFAR10',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET18_CIFAR100_BASE = {
    'model_type': 'ResNet18',
    'dataset': 'CIFAR100',
    'num_epochs': 300,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET18_TINY_BASE = {
    'model_type': 'ResNet18',
    'dataset': 'TINY',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

# ------ ResNet-50 ------
RESNET50_CIFAR10_BASE = {
    'model_type': 'ResNet50',
    'dataset': 'CIFAR10',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET50_CIFAR100_BASE = {
    'model_type': 'ResNet50',
    'dataset': 'CIFAR100',
    'num_epochs': 300,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET50_TINY_BASE = {
    'model_type': 'ResNet50',
    'dataset': 'TINY',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

# ------ VGG-16 ------
VGG16_CIFAR10_BASE = {
    'model_type': 'VGG16_CIFAR_BN',
    'dataset': 'CIFAR10',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

VGG16_CIFAR100_BASE = {
    'model_type': 'VGG16_CIFAR_BN',
    'dataset': 'CIFAR100',
    'num_epochs': 300,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

VGG16_TINY_BASE = {
    'model_type': 'VGG16_CIFAR_BN',
    'dataset': 'TINY',
    'num_epochs': 200,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

# ------

RESNET18_CIFAR100_BASE_ADAMW = {
    'model_type': 'ResNet18',
    'dataset': 'CIFAR100',
    'num_epochs': 300,
    'batch_size': 128,
    'learning_rate': 0.001,
    'weight_decay': 0.01,
    'num_processes': 5,
    'optimizer': 'adamw',
}

RESNET18_CIFAR100_BASE_MUON = {
    'model_type': 'ResNet18',
    'dataset': 'CIFAR100',
    'num_epochs': 300,
    'batch_size': 128,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,
    'num_processes': 5,
    'optimizer': 'muon',
}



RESNET18_IMAGENET_BASE = {
    'model_type': 'ResNet18',
    'dataset': 'IMAGENET',
    'num_epochs': 100,
    'batch_size': 256,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,
}

# ------ ImageNet-100 ------
RESNET18_IMAGENET100_BASE = {
    'model_type': 'ResNet18',
    'dataset': 'IMAGENET100',
    'num_epochs': 100,
    'batch_size': 256,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET50_IMAGENET100_BASE = {
    'model_type': 'ResNet50',
    'dataset': 'IMAGENET100',
    'num_epochs': 100,
    'batch_size': 64,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

VGG16_IMAGENET100_BASE = {
    'model_type': 'VGG16_CIFAR_BN',
    'dataset': 'IMAGENET100',
    'num_epochs': 100,
    'batch_size': 256,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,

    'num_processes': 3,
}

RESNET50_IMAGENET_BASE = {
    'model_type': 'ResNet50',
    'dataset': 'IMAGENET',
    'num_epochs': 100,
    'batch_size': 64,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,
}

VGG16_IMAGENET_BASE = {
    'model_type': 'VGG16_CIFAR_BN',
    'dataset': 'IMAGENET',
    'num_epochs': 100,
    'batch_size': 256,
    'learning_rate': 0.1,
    'weight_decay': 5e-4,
}

# ------ Methods ------

DENSE_BASE = {
    'sparsity': 0.0,
    'mlp_sparsity': 0.0,
    'link_update_ratio': 0.0,
}

SET_BASE = {
    'sparsity': 0.70,
    'mlp_sparsity': 0.0,
    'link_update_ratio': 0.5,
    'remove_method': 'wm',
    'regrow_method': 'rand',

    'soft': False,
    'use_ss': False,
}

# CHT_BASE = {
#     'sparsity': 0.70,
#     'mlp_sparsity': 0.0,
#     'link_update_ratio': 0.5,
#     'remove_method': 'wm',
#     'regrow_method': 'L3n',

#     'soft': False,
#     'use_ss': False,
# }

CHTss_BASE = {
    'sparsity': 0.70,
    'mlp_sparsity': 0.0,
    'link_update_ratio': 0.5,
    'remove_method': 'wm',
    'regrow_method': 'L3n',

    'soft': True,
    'delta': 0.25,
    'delta_max': 0.75,
    'delta_d': 0.01,
    'delta_remove': 1.0,
    
    'use_ss': True,
    'ss_sparsity_initial': 0.5,
    'ss_k': 1,
    'ss_duration': 225,
}


# Preset configurations dictionary
PRESET_CONFIGS = {

    # ------ ResNet-18 ------
    'res18-cifar10-chtss': {
        **RESNET18_CIFAR10_BASE,
        **CHTss_BASE,
    },
    'res18-cifar10-set': {
        **RESNET18_CIFAR10_BASE,
        **SET_BASE,
    },
    'res18-cifar100-chtss': {
        **RESNET18_CIFAR100_BASE,
        **CHTss_BASE,
    },
    'res18-cifar100-set': {
        **RESNET18_CIFAR100_BASE,
        **SET_BASE,
    },
    'res18-tiny-chtss': {
        **RESNET18_TINY_BASE,
        **CHTss_BASE,
    },
    'res18-tiny-set': {
        **RESNET18_TINY_BASE,
        **SET_BASE,
    },

    # ------ ResNet-50 ------
    'res50-cifar10-chtss': {
        **RESNET50_CIFAR10_BASE,
        **CHTss_BASE,
    },
    'res50-cifar10-set': {
        **RESNET50_CIFAR10_BASE,
        **SET_BASE,
    },
    'res50-cifar100-chtss': {
        **RESNET50_CIFAR100_BASE,
        **CHTss_BASE,
    },
    'res50-cifar100-set': {
        **RESNET50_CIFAR100_BASE,
        **SET_BASE,
    },
    'res50-tiny-chtss': {
        **RESNET50_TINY_BASE,
        **CHTss_BASE,
    },
    'res50-tiny-set': {
        **RESNET50_TINY_BASE,
        **SET_BASE,
    },

    # ------ VGG-16 ------
    'vgg16-cifar10-chtss': {
        **VGG16_CIFAR10_BASE,
        **CHTss_BASE,
    },
    'vgg16-cifar10-set': {
        **VGG16_CIFAR10_BASE,
        **SET_BASE,
    },
    'vgg16-cifar100-chtss': {
        **VGG16_CIFAR100_BASE,
        **CHTss_BASE,
    },
    'vgg16-cifar100-set': {
        **VGG16_CIFAR100_BASE,
        **SET_BASE,
    },
    'vgg16-tiny-chtss': {
        **VGG16_TINY_BASE,
        **CHTss_BASE,
    },
    'vgg16-tiny-set': {
        **VGG16_TINY_BASE,
        **SET_BASE,
    },

    # ------

    'res18-cifar100-ds': {
        **RESNET18_CIFAR100_BASE,
        **DENSE_BASE,
    },

    'res18-cifar100-chtss-adamw': {
        **RESNET18_CIFAR100_BASE_ADAMW,
        **CHTss_BASE,
    },

    'res18-cifar100-chtss-muon': {
        **RESNET18_CIFAR100_BASE_MUON,
        **CHTss_BASE,
    },

    'res18-tiny-ds': {
        **RESNET18_TINY_BASE,
        **DENSE_BASE,
    },


    'res18-imagenet-ds': {
        **RESNET18_IMAGENET_BASE,
        **DENSE_BASE,
    },

    'res18-imagenet-chtss': {
        **RESNET18_IMAGENET_BASE,
        **CHTss_BASE,
    },
    'res50-imagenet-chtss': {
        **RESNET50_IMAGENET_BASE,
        **CHTss_BASE,
    },
    'vgg16-imagenet-chtss': {
        **VGG16_IMAGENET_BASE,
        **CHTss_BASE,
    },

    # ------ ImageNet-100 ------
    'res18-in100-ds': {
        **RESNET18_IMAGENET100_BASE,
        **DENSE_BASE,
    },
    'res18-in100-set': {
        **RESNET18_IMAGENET100_BASE,
        **SET_BASE,
    },
    'res18-in100-chtss': {
        **RESNET18_IMAGENET100_BASE,
        **CHTss_BASE,
        'ss_duration': 75,   # match num_epochs=100 (CHTss_BASE=225 is tuned for 300-epoch CIFAR)
    },
    'res50-in100-chtss': {
        **RESNET50_IMAGENET100_BASE,
        **CHTss_BASE,
        'ss_duration': 75,
    },
    'vgg16-in100-chtss': {
        **VGG16_IMAGENET100_BASE,
        **CHTss_BASE,
        'ss_duration': 75,
    },
}


def get_preset_config(preset_name: str) -> Dict[str, Any]:
    """
    Get preset configuration
    
    Args:
        preset_name: Preset configuration name
        
    Returns:
        Preset configuration dictionary
        
    Raises:
        ValueError: If preset name doesn't exist
    """
    if preset_name not in PRESET_CONFIGS:
        available_presets = ', '.join(PRESET_CONFIGS.keys())
        raise ValueError(f'Preset "{preset_name}" not found. Available presets: {available_presets}')
    
    return PRESET_CONFIGS[preset_name].copy()


def get_valid_parameters() -> set:
    """
    Get set of all valid parameter names from arg_parser
    
    Returns:
        Set of valid parameter names
    """
    return {f.name for f in fields(Args)}


def validate_override_parameters(overrides: Dict[str, Any]) -> None:
    """
    Validate that all override parameters are valid
    
    Args:
        overrides: Dictionary of override parameters
        
    Raises:
        ValueError: If any override parameter is not valid
    """
    valid_params = get_valid_parameters()
    invalid_params = []
    
    for param in overrides.keys():
        if param not in valid_params:
            invalid_params.append(param)
    
    if invalid_params:
        raise ValueError(f'Invalid override parameters: {", ".join(invalid_params)}')


def parse_override_args(override_args: list) -> Dict[str, Any]:
    """
    Parse override arguments in format key=value
    
    Args:
        override_args: List of override arguments
        
    Returns:
        Dictionary of override parameters
        
    Raises:
        ValueError: If override format is invalid or parameters are not valid
    """
    overrides = {}
    
    for arg in override_args:
        if '=' not in arg:
            raise ValueError(f'Invalid override format: {arg}. Use format: key=value')
        
        key, value = arg.split('=', 1)
        key = key.strip()
        value = value.strip()
        
        # Convert value to appropriate type
        if value.lower() == 'true':
            overrides[key] = True
        elif value.lower() == 'false':
            overrides[key] = False
        elif value.lower() == 'none':
            overrides[key] = None
        else:
            # Try to convert to int or float
            try:
                if '.' in value:
                    overrides[key] = float(value)
                else:
                    overrides[key] = int(value)
            except ValueError:
                overrides[key] = value
    
    # Validate all override parameters
    validate_override_parameters(overrides)
    
    return overrides


def merge_config_with_overrides(base_config: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge base configuration with overrides
    
    Args:
        base_config: Base preset configuration
        overrides: Override parameters
        
    Returns:
        Merged configuration
    """
    merged_config = base_config.copy()
    
    for key, value in overrides.items():
        if value is None:
            # Remove parameter if value is None
            merged_config.pop(key, None)
        else:
            merged_config[key] = value
    
    return merged_config


def build_command_args(preset_config: Dict[str, Any], gpus: str, tag: str) -> list:
    """
    Build command line arguments list
    
    Args:
        preset_config: Preset configuration dictionary
        gpus: GPU devices string
        tag: Experiment tag
        
    Returns:
        Command line arguments list
    """
    is_distributed = preset_config.get('distributed', False)
    
    if is_distributed and gpus:
        args = ['torchrun', f'--nproc_per_node={len(gpus)}', 'experiments.py']
    else:
        args = ['python', 'experiments.py']
    
    # Add parameters from preset configuration
    for key, value in preset_config.items():
        if isinstance(value, bool):
            if value:
                args.append(f'--{key}')
        else:
            args.append(f'--{key}')
            args.append(str(value))
    
    # Add GPU and tag parameters
    if gpus and not is_distributed:
        args.extend(['--gpus', gpus])
    if tag:
        args.extend(['--tag', tag])
    
    return args


def list_presets():
    """List all available preset configurations"""
    print('Available preset configurations:')
    print('=' * 50)
    
    for preset_name in PRESET_CONFIGS.keys():
        preset_config = PRESET_CONFIGS[preset_name]
        print(f'\n{preset_name}:')
        print(f'  Model: {preset_config["model_type"]}')
        print(f'  Dataset: {preset_config["dataset"]}')
        print(f'  Sparsity: {preset_config["sparsity"]}')
        print(f'  CH method: {preset_config.get("ch_method", "CH3")}')
        print(f'  Soft: {preset_config.get("soft", False)}')
    
    print('\n' + '=' * 50)
    print('Valid override parameters:')
    valid_params = get_valid_parameters()
    print(', '.join(sorted(valid_params)))


def create_parser() -> argparse.ArgumentParser:
    """Create command line argument parser"""
    parser = argparse.ArgumentParser(
        description='CHT-CNN Training Preset Manager',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    
    parser.add_argument(
        'preset',
        type=str,
        nargs='?',
        help='Preset configuration name'
    )
    
    parser.add_argument(
        '--gpus',
        type=str,
        default='',
        help='GPU devices string like "0123"'
    )
    
    parser.add_argument(
        '--tag',
        type=str,
        default='',
        help='Experiment tag'
    )
    
    parser.add_argument(
        '--list',
        action='store_true',
        help='List all available preset configurations'
    )
    
    parser.add_argument(
        '--override',
        type=str,
        nargs='+',
        help='Override preset parameters. Format: key=value (e.g., --override num_epochs=50 sparsity=0.7)'
    )
    
    return parser


def main():
    """Main function"""
    parser = create_parser()
    args = parser.parse_args()
    
    # If --list is specified, list all presets
    if args.list:
        list_presets()
        return
    
    # If no preset name is specified and not --list, print all preset names
    if not args.preset:
        for preset_name in PRESET_CONFIGS.keys():
            print(preset_name)
        return
    
    try:
        # Get preset configuration
        preset_config = get_preset_config(args.preset)
        
        # Apply overrides if specified
        if args.override:
            try:
                overrides = parse_override_args(args.override)
                preset_config = merge_config_with_overrides(preset_config, overrides)
                print(f'Applied overrides: {overrides}')
            except ValueError as e:
                print(f'Error parsing override arguments: {e}')
                sys.exit(1)
        
        # Build command arguments
        command_args = build_command_args(preset_config, args.gpus, args.tag)
        
        # Show command to be executed
        print('Command to be executed:')
        print(' '.join(command_args))
        print()
        
        # Execute command
        print(f'Starting experiment with preset "{args.preset}"...')
        print('=' * 60)
        
        is_distributed = preset_config.get('distributed', False)
        gpu_list = ','.join(args.gpus) if args.gpus else ''
        env = {**os.environ, 'CUDA_VISIBLE_DEVICES': gpu_list} if is_distributed and args.gpus else None
        # result = subprocess.run(command_args, check=True, env=env)
        process = subprocess.Popen(
            command_args,
            env=env,
            preexec_fn=os.setsid   # ⭐ 创建新的进程组（核心！）
        )

        try:
            process.wait()
        except KeyboardInterrupt:
            print("Ctrl+C detected, killing all subprocesses...")
            
            # ⭐ 杀整个进程组（包括 train.py + DDP 子进程）
            os.killpg(os.getpgid(process.pid), signal.SIGTERM)
            
            process.wait()
        
        print('=' * 60)
        print('Experiment completed!')
        
    except ValueError as e:
        print(f'Error: {e}')
        sys.exit(1)
    except subprocess.CalledProcessError as e:
        print(f'Experiment failed: {e}')
        sys.exit(1)
    except KeyboardInterrupt:
        print('\nExperiment interrupted by user')
        sys.exit(1)


if __name__ == '__main__':
    main()
