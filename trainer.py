import os
os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'  # For deterministic training

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import MultiStepLR, CosineAnnealingLR, SequentialLR, LinearLR
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms
from torch.amp import autocast, GradScaler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
import numpy as np
import random
import sys
from datetime import datetime
from tqdm import tqdm
from copy import deepcopy
from pathlib import Path
from muon import SingleDeviceMuon

import models
# from cht_layer import CHTConfig
from cht_layer_ch import Conv2d_CHT, CHTConfig
from arg_parser import Args
from dataclasses import fields
from utils import TinyImageNetDataset, ImageNet100Dataset, save_checkpoint_for_training, load_checkpoint_for_training
from config import STORAGE_DIR
from utils import DatasetWrapper
from optimizer_utils import NormSGD, reset_momentum, mask_momentum


def _weight_momentum_by_param(optimizer):
    """``{param: tensor}`` for CHT mwm: SGD/Muon use ``momentum_buffer``, AdamW uses ``exp_avg``."""
    mapping = {}
    if isinstance(optimizer, (optim.SGD, SingleDeviceMuon)):
        for group in optimizer.param_groups:
            for param in group['params']:
                state = optimizer.state.get(param)
                if not state:
                    continue
                buf = state.get('momentum_buffer')
                if buf is not None:
                    mapping[param] = buf
    elif isinstance(optimizer, optim.AdamW):
        for group in optimizer.param_groups:
            for param in group['params']:
                state = optimizer.state.get(param)
                if not state:
                    continue
                buf = state.get('exp_avg')
                if buf is not None:
                    mapping[param] = buf
    else:
        raise NotImplementedError(
            f'Optimizer type {type(optimizer).__name__} is not supported in _weight_momentum_by_param.'
        )
    return mapping


def _weight_momentum_by_param_union(optimizers):
    if optimizers is None:
        return None
    if not isinstance(optimizers, (list, tuple)):
        optimizers = [optimizers]
    merged = {}
    for opt in optimizers:
        if opt is None:
            continue
        merged.update(_weight_momentum_by_param(opt))
    return merged or None


def _weight_gradient_by_param_union(optimizers):
    if optimizers is None:
        return None
    if not isinstance(optimizers, (list, tuple)):
        optimizers = [optimizers]
    merged = {}
    for opt in optimizers:
        if opt is None:
            continue
        for group in opt.param_groups:
            for param in group['params']:
                if param.grad is None:
                    continue
                merged[param] = param.grad.detach().clone()
    return merged or None


# class TeeStream:
#     def __init__(self, *streams):
#         self.streams = streams

#     def write(self, data):
#         for stream in self.streams:
#             stream.write(data)
#         return len(data)

#     def flush(self):
#         for stream in self.streams:
#             stream.flush()

#     def isatty(self):
#         return any(getattr(stream, 'isatty', lambda: False)() for stream in self.streams)

#     def fileno(self):
#         for stream in self.streams:
#             if hasattr(stream, 'fileno'):
#                 return stream.fileno()
#         raise OSError('No file descriptor available')


# def setup_output_logging(output_dir):
#     if output_dir is None:
#         return

#     output_dir = Path(output_dir)
#     output_dir.mkdir(parents=True, exist_ok=True)
#     log_file_path = output_dir / 'log.txt'

#     # Avoid wrapping streams repeatedly in the same process.
#     if getattr(sys.stdout, '_tee_log_path', None) == str(log_file_path):
#         return

#     log_file = open(log_file_path, 'a', encoding='utf-8', buffering=1)
#     sys.stdout = TeeStream(sys.__stdout__, log_file)
#     sys.stderr = TeeStream(sys.__stderr__, log_file)
#     sys.stdout._tee_log_path = str(log_file_path)
#     sys.stderr._tee_log_path = str(log_file_path)


def save_checkpoint(model, checkpoint_path):
    """
    Save model checkpoint for inference/evaluation.
    Only saves essential information needed to reconstruct the model.
    
    Args:
        model: Model to save
        checkpoint_path: Checkpoint save path
    """
    # Prepare checkpoint data for inference
    checkpoint = {
        # Model state
        'model_state_dict': model.state_dict(),
        
        # Model configuration
        'model_config': {
            'model_type': model.__class__.__name__,
            'cht_config': model.cht_config,
            'num_classes': getattr(model, 'num_classes', 10)
        },
        
        # Model stats
        'model_attributes': {
            'best_val_accuracy': getattr(model, 'best_val_accuracy', None),
            'best_epoch': getattr(model, 'best_epoch', None),
            'test_accuracy': getattr(model, 'test_accuracy', None),
            'val_acc_history': getattr(model, 'val_acc_history', None),
            'val_loss_history': getattr(model, 'val_loss_history', None),
            'train_loss_history': getattr(model, 'train_loss_history', None),
            'train_acc_history': getattr(model, 'train_acc_history', None),
            'test_acc_history': getattr(model, 'test_acc_history', None)
        },
        
        # Metadata
        'timestamp': datetime.now().isoformat(),
    }
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)
    print(f'[INFO] Model checkpoint saved to: {checkpoint_path}')


def load_checkpoint(checkpoint_path):  # TODO: fix this func for unshared masks
    """
    Load model checkpoint for inference/evaluation.
    
    Args:
        checkpoint_path: Checkpoint file path
        
    Returns:
        tuple: (model, model_config, model_attributes)
    """
    if not Path(checkpoint_path).exists():
        raise FileNotFoundError(f'Checkpoint file not found: {checkpoint_path}')
    
    print(f'[INFO] Loading model checkpoint from: {checkpoint_path}')
    
    # Load checkpoint with weights_only=False for compatibility with custom objects
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Extract model configuration and attributes
    model_config = checkpoint.get('model_config', {})
    print(f'[INFO] Loaded model config: {model_config}')
    model_attributes = checkpoint.get('model_attributes', {})
    
    # Create model based on configuration
    model_type = model_config.get('model_type')
    cht_config = model_config.get('cht_config')
    num_classes = model_config.get('num_classes', 10)
    
    if model_type == 'LeNet':
        model = models.LeNet(cht_config)
    elif model_type == 'LeNet_7':
        model = models.LeNet_7(cht_config)
    elif model_type == 'VGG16_CIFAR_BN':
        model = models.VGG16_CIFAR_BN(cht_config, num_classes)
    elif model_type == 'ResNet18':
        model = models.ResNet18(cht_config, num_classes)
    elif model_type == 'ResNet50':
        model = models.ResNet50(cht_config, num_classes)
    elif model_type == 'ResNet50_CIFAR':
        model = models.ResNet50_CIFAR(cht_config, num_classes)
    elif model_type == 'ResNet152':
        model = models.ResNet152(cht_config, num_classes)
    elif model_type == 'VGG16_HPBL':
        model = models.VGG16_CIFAR_BN_HPBL(cht_config, num_classes)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    
    # Pre-process checkpoint state dict to handle mask keys
    state_dict = checkpoint['model_state_dict']
    
    # Extract mask keys and create corresponding buffers in the model
    mask_keys = [key for key in state_dict.keys() if key.endswith('.mask') or key.endswith('.hidden_mask')]
    if mask_keys:
        print(f'[INFO] Found {len(mask_keys)} mask keys in checkpoint')
        for key in mask_keys:
            # Parse the key to get module path and create buffer
            # Example: 'features.0.mask' -> module_path = 'features.0', buffer_name = 'mask'
            parts = key.split('.')
            buffer_name = parts[-1]  # 'mask' or 'hidden_mask'
            module_path = '.'.join(parts[:-1])  # 'features.0'
            
            # Get the module by path
            module = model
            for part in module_path.split('.'):
                if part.isdigit():
                    module = module[int(part)]
                else:
                    module = getattr(module, part)
            
            mask_tensor = state_dict[key]
            module.register_buffer(buffer_name, mask_tensor)
            print(f'[INFO] Created buffer {key} with shape {mask_tensor.shape}')
    
    # Load model state with strict=False to handle missing keys
    missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
    if missing_keys:
        print(f'[WARNING] Missing keys when loading model: {missing_keys}')
    if unexpected_keys:
        print(f'[WARNING] Unexpected keys when loading model: {unexpected_keys}')
    
    # Set mask_initialized to True for all CHT layers that have masks loaded
    for module in model.modules():
        if hasattr(module, 'mask_initialized') and hasattr(module, 'mask'):
            print('[INFO] mask init flag is set')
            module.mask_initialized = True
    
    # Restore model attributes if they exist
    for attr_name, attr_value in model_attributes.items():
        if attr_value is not None:
            setattr(model, attr_name, attr_value)
    
    print(f'[INFO] Model loaded successfully')
    print(f'[INFO] Model type: {model_type}')
    print(f'[INFO] Number of classes: {num_classes}')
    
    return model, model_config, model_attributes


def load_data(dataset_name, batch_size, seed, process_id=0, distributed=False, world_size=1):    
    data_dir = Path(STORAGE_DIR) / 'data'
    if dataset_name.upper() == 'MNIST':
        train_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        test_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.MNIST(
            root=data_dir, 
            train=True, 
            download=True
        )
        
        test_dataset = datasets.MNIST(
            root=data_dir, 
            train=False, 
            download=True, 
            transform=test_transform
        )
    elif dataset_name.upper() == 'FASHIONMNIST':
        train_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        test_transform = transforms.Compose([
            transforms.Resize((28, 28)),
            transforms.ToTensor(),
            transforms.Normalize((0.1307,), (0.3081,))
        ])
        
        train_dataset = datasets.FashionMNIST(
            root=data_dir, 
            train=True, 
            download=True
        )
        
        test_dataset = datasets.FashionMNIST(
            root=data_dir, 
            train=False, 
            download=True, 
            transform=test_transform
        )
    elif dataset_name.upper() == 'CIFAR10':
        # CIFAR10 transforms with data augmentation for training
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
        ])
        
        train_dataset = datasets.CIFAR10(
            root=data_dir, 
            train=True, 
            download=True
        )
        
        test_dataset = datasets.CIFAR10(
            root=data_dir, 
            train=False, 
            download=True, 
            transform=test_transform
        )
    elif dataset_name.upper() == 'CIFAR100':
        # CIFAR100 transforms with data augmentation for training
        train_transform = transforms.Compose([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        test_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
        ])
        
        train_dataset = datasets.CIFAR100(
            root=data_dir, 
            train=True, 
            download=True
        )
        
        test_dataset = datasets.CIFAR100(
            root=data_dir, 
            train=False, 
            download=True, 
            transform=test_transform
        )
    elif dataset_name.upper() == 'IMAGENET':
        # ImageNet transforms with data augmentation for training
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            # transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        imagenet_root = data_dir / 'imagenet'
        train_dataset = datasets.ImageFolder(
            root=imagenet_root / 'train'
        )

        test_dataset = datasets.ImageFolder(
            root=imagenet_root / 'test',
            transform=test_transform
        )
    elif dataset_name.upper() == 'TINY':
        # Tiny ImageNet transforms with data augmentation for training
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(64),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        test_transform = transforms.Compose([
            transforms.Resize(64),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        tiny_imagenet_root = data_dir / 'tiny-imagenet-200'
        
        train_dataset = TinyImageNetDataset(
            root_dir=tiny_imagenet_root,
            split='train'
        )
        
        test_dataset = TinyImageNetDataset(
            root_dir=tiny_imagenet_root,
            split='val',
            transform=test_transform
        )
    elif dataset_name.upper() in ('IMAGENET100', 'IN100'):
        # ImageNet-100 (HF parquet). Source images are ~160px on the shorter
        # side; we follow the standard ImageNet 224 pipeline for consistency
        # with the IMAGENET branch above.
        train_transform = transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        test_transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        imagenet100_root = data_dir / 'imagenet-100'

        train_dataset = ImageNet100Dataset(
            root_dir=imagenet100_root,
            split='train'
        )

        test_dataset = ImageNet100Dataset(
            root_dir=imagenet100_root,
            split='validation',
            transform=test_transform
        )
    else:
        raise ValueError(f"Unsupported dataset: {dataset_name}.")
    
    # Split training data according to train_ratio (default 0.9)
    train_ratio = 0.9
    train_size = int(train_ratio * len(train_dataset))
    val_size = len(train_dataset) - train_size
    
    train_dataset, val_dataset = random_split(
        train_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(seed)
    )
    train_dataset = DatasetWrapper(train_dataset, transform=train_transform)
    val_dataset = DatasetWrapper(val_dataset, transform=test_transform)
        
    # Create data loaders
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=16)
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=16)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=16)
    train_sampler = DistributedSampler(
        train_dataset, num_replicas=world_size, rank=process_id
    ) if distributed else None
    if distributed:
        n_workers = 16
    else:
        n_workers = 0  # Set to 0 for debugging to avoid multiprocessing issues

    # ImageNet 常是数据加载瓶颈：开启 pin_memory / persistent_workers / prefetch
    # 喂饱 GPU（避免每个 epoch 反复重建 worker、H2D 拷贝不重叠）；并给 val/test 也
    # 分配 worker（原来是 0，单线程全量评估很慢）。不改动确定性设置以保留可复现。
    def _loader_kwargs(nw):
        kw = dict(num_workers=nw, pin_memory=True)
        if nw > 0:
            kw['persistent_workers'] = True
            kw['prefetch_factor'] = 4
        return kw

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size,
        sampler=train_sampler, shuffle=(train_sampler is None),
        drop_last=True, **_loader_kwargs(n_workers)
    )
    val_sampler = DistributedSampler(val_dataset, shuffle=False) if distributed else None
    test_sampler = DistributedSampler(test_dataset, shuffle=False) if distributed else None
    eval_workers = min(8, n_workers)

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        sampler=val_sampler,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(eval_workers)
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        sampler=test_sampler,
        shuffle=False,
        drop_last=False,
        **_loader_kwargs(eval_workers)
    )
    # val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=n_workers)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=n_workers)
        
    # # Create data loaders
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    # val_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    # test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader, test_loader, train_sampler


def apply_conv2d_cht_grad_mask(model):
    for module in model.modules():
        if isinstance(module, Conv2d_CHT):
            assert getattr(module, 'weight', None) is not None, "module.weight is None"
            assert module.weight.grad is not None, "module.weight.grad is None"
            assert getattr(module, 'mask', None) is not None, "module.mask is None"
            module.weight.grad.mul_(module.mask.unsqueeze(-1).unsqueeze(-1))


# ==========================================================================
# Full training-state checkpointing for crash-safe resume.
# A rolling "resume.pth" is written at the end of every fully-completed epoch,
# so training can restart from the last finished epoch with all state restored:
# weights + CHT mask buffers, per-layer CHT evolve scalar state (not in
# state_dict), all optimizers/schedulers, the AMP scaler, best-model bookkeeping,
# metric histories, and the RNG states.
# ==========================================================================

def _iter_cht_modules(model):
    return [m for m in model.modules() if isinstance(m, Conv2d_CHT)]


def load_topology_and_reinit(model, ckpt_path, process_id=0):
    """Fixed-topology retrain hook.

    Copy the per-layer Conv2d_CHT `mask` (topology) from a trained checkpoint
    into `model`, keep the freshly-initialized weights (masked-out entries are
    zeroed so previously-pruned links stay 0), and freeze the topology by
    disabling link updates so the mask never changes during retraining.
    """
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state = ckpt.get('model_state_dict', ckpt) if isinstance(ckpt, dict) else ckpt

    n_layers, n_active, n_total = 0, 0, 0
    for name, module in model.named_modules():
        if not isinstance(module, Conv2d_CHT):
            continue
        # Match the mask key, tolerating an extra/missing 'module.' (DDP) prefix.
        key = f'{name}.mask'
        if key not in state:
            alt = key[len('module.'):] if key.startswith('module.') else 'module.' + key
            key = alt if alt in state else key
        if key not in state:
            raise KeyError(f'[topology_ckpt] mask for layer "{name}" not found in {ckpt_path}')

        mask = state[key].to(dtype=module.mask.dtype, device=module.mask.device)
        if mask.shape != module.mask.shape:
            raise ValueError(f'[topology_ckpt] mask shape mismatch at "{name}": '
                             f'ckpt {tuple(mask.shape)} vs model {tuple(module.mask.shape)}')
        with torch.no_grad():
            module.mask.copy_(mask)
            # keep only the active weights (freshly initialized); zero pruned links
            module.weight.mul_(module.mask.view(module.c_out, module.c_in, 1, 1))

        # Freeze the topology: no link removal/regrow during retraining.
        module.link_update_ratio = 0.0
        module.num_update = 0
        module.use_ss = False
        active = int(module.mask.sum().item())
        module.num_active = active
        module.num_zeros = module.mask.numel() - active
        module.sparsity = 1.0 - active / module.mask.numel()

        n_layers += 1
        n_active += active
        n_total += module.mask.numel()

    if process_id == 0:
        print(f'[topology_ckpt] Loaded fixed topology from {ckpt_path}: '
              f'{n_layers} Conv2d_CHT layers, active {n_active}/{n_total} '
              f'(overall sparsity {1 - n_active / max(1, n_total):.4f}). '
              f'Weights reinitialized; topology frozen.')


def _gather_cht_state(model):
    """Collect per-Conv2d_CHT evolve state that is NOT part of state_dict()."""
    states = []
    for m in _iter_cht_modules(model):
        states.append({
            'num_active': int(m.num_active),
            'num_zeros': int(m.num_zeros),
            'num_update': int(m.num_update),
            'evolve_count': int(getattr(m, 'evolve_count', 0)),
            'sparsity': float(m.sparsity),
            'delta': float(m.delta),
            'delta_remove': float(getattr(m, 'delta_remove', m.delta)),
        })
    return states


def _restore_cht_state(model, states):
    mods = _iter_cht_modules(model)
    if not states or len(mods) != len(states):
        print(f'[WARN] CHT state count mismatch ({len(mods)} vs '
              f'{len(states) if states else 0}); skip restoring evolve state')
        return
    for m, s in zip(mods, states):
        m.num_active = int(s['num_active'])
        m.num_zeros = int(s['num_zeros'])
        m.num_update = int(s['num_update'])
        if hasattr(m, 'evolve_count'):
            m.evolve_count = int(s['evolve_count'])
        m.sparsity = float(s['sparsity'])
        m.delta = float(s['delta'])
        if hasattr(m, 'delta_remove'):
            m.delta_remove = float(s['delta_remove'])


def _move_optimizer_state_to_device(optimizer, device):
    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)


def save_resume_checkpoint(path, raw_model, opt_list, sch_list, scaler, epoch, args, train_state):
    """Atomically write the full training state for the just-finished `epoch`."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': raw_model.state_dict(),
        'optimizer_state_dicts': [o.state_dict() for o in opt_list],
        'scheduler_state_dicts': [s.state_dict() for s in sch_list],
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        'cht_state': _gather_cht_state(raw_model),
        'best_val_acc': train_state['best_val_acc'],
        'best_val_loss': train_state['best_val_loss'],
        'best_epoch_acc': train_state['best_epoch_acc'],
        'best_epoch_loss': train_state['best_epoch_loss'],
        'best_model_state_acc': train_state['best_model_state_acc'],
        'best_model_state_loss': train_state['best_model_state_loss'],
        'histories': train_state['histories'],
        'random_state': random.getstate(),
        'numpy_state': np.random.get_state(),
        'torch_state': torch.get_rng_state(),
        'cuda_state': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        'timestamp': datetime.now().isoformat(),
    }
    # Atomic write: dump to a temp file then rename, so a crash mid-write can
    # never corrupt the previous good checkpoint.
    tmp_path = f'{path}.tmp'
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def load_resume_checkpoint(path, raw_model, opt_list, sch_list, scaler, device):
    """Restore the full training state saved by `save_resume_checkpoint`."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=False)

    missing, unexpected = raw_model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    if missing:
        print(f'[WARNING] Missing keys when loading model: {missing}')
    if unexpected:
        print(f'[WARNING] Unexpected keys when loading model: {unexpected}')
    raw_model.to(device)

    for opt, sd in zip(opt_list, checkpoint.get('optimizer_state_dicts', [])):
        opt.load_state_dict(sd)
        _move_optimizer_state_to_device(opt, device)
    for sch, sd in zip(sch_list, checkpoint.get('scheduler_state_dicts', [])):
        sch.load_state_dict(sd)
    if scaler is not None and checkpoint.get('scaler_state_dict') is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])

    _restore_cht_state(raw_model, checkpoint.get('cht_state', []))

    if 'random_state' in checkpoint:
        random.setstate(checkpoint['random_state'])
    if 'numpy_state' in checkpoint:
        np.random.set_state(checkpoint['numpy_state'])
    if checkpoint.get('torch_state') is not None:
        torch.set_rng_state(checkpoint['torch_state'])
    if checkpoint.get('cuda_state') is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(checkpoint['cuda_state'])
        except Exception as e:
            print(f'[WARN] Failed to restore CUDA RNG state: {e}')

    return checkpoint


def train_model(model, train_loader, val_loader, test_loader, num_epochs, learning_rate,
                args: Args, device, process_id=0, checkpoint=None, train_sampler=None,
                glia_learning_rate=None):
    
    # Initialize Mixed Precision Training
    scaler = None
    if args.use_amp:
        scaler = GradScaler(device.type)
        if process_id == 0:
            print('[INFO] Using Mixed Precision Training (AMP)')
    
    criterion = nn.CrossEntropyLoss()

    raw_model = model.module if isinstance(model, DDP) else model
    # optimizer = None
    # scheduler = None
    # optimizers = None
    # schedulers = None

    if glia_learning_rate is not None:
        named_params = list(model.named_parameters())
        glia_param_names = {n for n, p in named_params if 'glia_mlp' in n or 'expert_nonlinear' in n}
        glia_params = [p for n, p in named_params if n in glia_param_names]
        non_glia_params = [p for n, p in named_params if n not in glia_param_names]
        print(f'[DEBUG][MixLR] glia_learning_rate={glia_learning_rate}, global_lr={learning_rate}')
        print(f'[DEBUG][MixLR] GLIA params ({len(glia_params)}): {[n for n in glia_param_names]}')
        print(f'[DEBUG][MixLR] Non-GLIA params count: {len(non_glia_params)}')
    else:
        glia_params = None
        non_glia_params = None
        print(f'[DEBUG][MixLR] glia_learning_rate=None, using global lr={learning_rate} for all params')

    if args.optimizer == 'sgd':
        if glia_learning_rate is not None:
            optimizer = optim.SGD([
                {'params': non_glia_params},
                {'params': glia_params, 'lr': glia_learning_rate},
            ], lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
        else:
            optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    elif args.optimizer == 'normsgd':
        if glia_learning_rate is not None:
            optimizer = NormSGD(
                [{'params': non_glia_params},
                 {'params': glia_params, 'lr': glia_learning_rate}],
                lr=learning_rate,
                momentum=0.9,
                weight_decay=args.weight_decay,
                nesterov=True,
                beta2=0.99,
                eps=1e-8,
            )
        else:
            optimizer = NormSGD(
                model.parameters(),
                lr=learning_rate,
                momentum=0.9,
                weight_decay=args.weight_decay,
                nesterov=True,
                beta2=0.99,
                eps=1e-8,
            )
    elif args.optimizer == 'adamw':
        if glia_learning_rate is not None:
            optimizer = optim.AdamW([
                {'params': non_glia_params},
                {'params': glia_params, 'lr': glia_learning_rate},
            ], lr=learning_rate, weight_decay=args.weight_decay)
        else:
            optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=args.weight_decay)
    elif args.optimizer == 'muon':
        params = [p for p in model.parameters() if p.requires_grad]
        muon_params = [p for p in params if p.dim() == 4]
        sgd_params = [p for p in params if p.dim() != 4]

        if glia_learning_rate is not None:
            glia_set = set(id(p) for p in glia_params)
            muon_sgd_params = [p for p in sgd_params if id(p) not in glia_set]
        else:
            muon_sgd_params = sgd_params

        assert muon_params
        print(f'[DEBUG] Found {len(muon_params)} muon parameters')
        print(f'[DEBUG] Found {len(muon_sgd_params)} muon sgd parameters')

        optimizers = []
        if muon_params:
            optimizers.append(
                SingleDeviceMuon(
                    muon_params,
                    lr=learning_rate,
                    momentum=0.9,
                    weight_decay=args.weight_decay,
                )
            )
        if glia_learning_rate is not None and glia_params:
            optimizers.append(
                optim.SGD(
                    glia_params,
                    lr=glia_learning_rate,
                    momentum=0.9,
                    weight_decay=5e-4,
                    nesterov=True,
                )
            )
        if muon_sgd_params:
            optimizers.append(
                optim.SGD(
                    muon_sgd_params,
                    lr=0.1,
                    momentum=0.9,
                    weight_decay=5e-4,
                    nesterov=True,
                )
            )

        if not muon_params:
            raise ValueError('No parameters with dim == 4 found for muon optimizer.')
        optimizer = optimizers[0]
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}.")

    num_warmup_epochs = 5
    if args.optimizer == 'muon':
        schedulers = [
            optim.lr_scheduler.SequentialLR(
                opt,
                schedulers=[
                    optim.lr_scheduler.LinearLR(
                        opt,
                        start_factor=0.01,
                        end_factor=1.0,
                        total_iters=num_warmup_epochs,
                    ),
                    optim.lr_scheduler.CosineAnnealingLR(
                        optimizer=opt,
                        T_max=num_epochs - num_warmup_epochs,
                        eta_min=0,
                    ),
                ],
                milestones=[num_warmup_epochs],
            )
            for opt in optimizers
        ]
    else:
        scheduler = optim.lr_scheduler.SequentialLR(
            optimizer,
            schedulers=[
                optim.lr_scheduler.LinearLR(
                    optimizer,
                    start_factor=0.01,
                    end_factor=1.0,
                    total_iters=num_warmup_epochs,
                ),
                optim.lr_scheduler.CosineAnnealingLR(
                    optimizer=optimizer,
                    T_max=num_epochs - num_warmup_epochs,
                    eta_min=0,
                ),
            ],
            milestones=[num_warmup_epochs],
        )
    

    # if args.model_type == 'ResNet18':
    #     optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    #     # num_warmup_epochs = 10
    #     # scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #     #     optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=num_warmup_epochs),
    #     #     optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs-num_warmup_epochs, eta_min=0.001)
    #     # ], milestones=[num_warmup_epochs])
    #     scheduler = CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs, eta_min=0.001)
    #     # scheduler = MultiStepLR(optimizer, milestones=[60, 120, 160], gamma=0.2)

    # elif args.dataset.upper() == 'CIFAR10':
    #     if args.model_type == 'ResNet50_CIFAR':
    #         optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    #         num_warmup_epochs = 10
    #         scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #             optim.lr_scheduler.LinearLR(optimizer, start_factor=0.001, end_factor=1.0, total_iters=num_warmup_epochs),
    #             optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs-num_warmup_epochs, eta_min=0.001)
    #         ], milestones=[num_warmup_epochs])
    #     else:
    #         optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    #         num_warmup_epochs = 10
    #         scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #             optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1 * 0.5, end_factor=1.0, total_iters=num_warmup_epochs),
    #             optim.lr_scheduler.LinearLR(optimizer, start_factor=1.0, end_factor=0.01, total_iters=num_epochs - num_warmup_epochs),
    #             # optim.lr_scheduler.StepLR(optimizer, step_size=int(0.3 * num_epochs), gamma=0.1)
    #         ], milestones=[num_warmup_epochs])

    # elif args.dataset.upper() == 'CIFAR100':
    #     optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    #     num_warmup_epochs = 5
    #     # scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #     #     optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1 * 0.5, end_factor=1.0, total_iters=num_warmup_epochs),
    #     #     optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs-num_warmup_epochs, eta_min=0.001)
    #     # ], milestones=[num_warmup_epochs])
    #     scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #         optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=num_warmup_epochs),
    #         optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs-num_warmup_epochs, eta_min=1e-5)
    #     ], milestones=[num_warmup_epochs])
    # elif args.dataset.upper() == 'IMAGENET':
    #     optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay)
    #     num_warmup_epochs = 10
    #     scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #         optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=num_warmup_epochs),
    #         optim.lr_scheduler.StepLR(optimizer, step_size=30, gamma=0.1),
    #     ], milestones=[num_warmup_epochs])
    # elif args.dataset.upper() == 'TINY':
    #     optimizer = optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9, weight_decay=args.weight_decay, nesterov=True)
    #     num_warmup_epochs = 10
    #     scheduler = optim.lr_scheduler.SequentialLR(optimizer, schedulers=[
    #         optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, end_factor=1.0, total_iters=num_warmup_epochs),
    #         optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=num_epochs-num_warmup_epochs, eta_min=0.001)
    #     ], milestones=[num_warmup_epochs])
    # else:
    #     raise NotImplementedError(f"Unsupported dataset: {args.dataset}.")
    
    # Initialize best model tracking (pre-initialized so a resume or an early
    # crash never leaves these undefined for the final "load best model" step).
    best_val_loss = float('inf')
    best_val_acc = 0.
    best_epoch_acc = 0
    best_epoch_loss = 0
    best_model_state_acc = deepcopy(raw_model.state_dict())
    best_model_state_loss = deepcopy(raw_model.state_dict())
    start_epoch = 0
    val_acc_history = []  # Track validation accuracy history
    val_loss_history = []  # Track validation loss history
    train_loss_history = []  # Track training loss history
    train_acc_history = []  # Track training accuracy history
    test_acc_history = []  # Track test accuracy history

    # Normalize optimizers / schedulers to lists (muon setups use several).
    if args.optimizer == 'muon':
        opt_list = optimizers
        sch_list = schedulers
    else:
        opt_list = [optimizer]
        sch_list = [scheduler]

    # Rolling resume-checkpoint path. In distributed mode every rank loads the
    # same 'resume.pth' (rank 0 writes it); otherwise each process keeps its own.
    if checkpoint:
        resume_name = 'resume.pth' if args.distributed else f'resume-process{process_id}.pth'
        resume_path = Path(checkpoint) / resume_name
    else:
        resume_path = None

    # Resume from the last fully-completed epoch if a resume checkpoint exists.
    if resume_path is not None and resume_path.exists():
        try:
            ckpt = load_resume_checkpoint(
                str(resume_path), raw_model, opt_list, sch_list, scaler, device)
            start_epoch = int(ckpt['epoch']) + 1
            best_val_acc = ckpt.get('best_val_acc', best_val_acc)
            best_val_loss = ckpt.get('best_val_loss', best_val_loss)
            best_epoch_acc = ckpt.get('best_epoch_acc', best_epoch_acc)
            best_epoch_loss = ckpt.get('best_epoch_loss', best_epoch_loss)
            if ckpt.get('best_model_state_acc') is not None:
                best_model_state_acc = ckpt['best_model_state_acc']
            if ckpt.get('best_model_state_loss') is not None:
                best_model_state_loss = ckpt['best_model_state_loss']
            hist = ckpt.get('histories', {}) or {}
            val_acc_history = hist.get('val_acc_history', val_acc_history)
            val_loss_history = hist.get('val_loss_history', val_loss_history)
            train_loss_history = hist.get('train_loss_history', train_loss_history)
            train_acc_history = hist.get('train_acc_history', train_acc_history)
            test_acc_history = hist.get('test_acc_history', test_acc_history)
            if args.distributed:
                # Guarantee identical topology across ranks after resume.
                raw_model.sync_masks(src=0)
                dist.barrier()
            if process_id == 0:
                print(f'[INFO] Resumed from epoch {start_epoch} '
                      f'(best val acc {best_val_acc:.2f}% @ epoch {best_epoch_acc})')
        except Exception as e:
            print(f'[ERROR] Failed to load resume checkpoint: {e}')
            print('[INFO] Starting training from scratch')
            start_epoch = 0
    
    for epoch in range(start_epoch, num_epochs):
        if train_sampler is not None:
            train_sampler.set_epoch(epoch)
        # --- Training phase ---

        model.train()
        running_loss = 0.0
        train_correct = 0
        train_total = 0
        for batch_idx, (data, target) in tqdm(
            enumerate(train_loader),
            total=len(train_loader), 
            desc=f'Epoch {epoch+1}/{num_epochs}', 
            disable=process_id != 0,
            leave=False
        ):
            # if batch_idx > 10:
            #     break  # Limit to first 10 batches for debugging
            data, target = data.to(device), target.to(device)
            
            # # Debugging
            # with torch.no_grad():
            #     model(data)  # Some params of the model are initialized lazily
            #     if process_id == 0:
            #         print('\nEvolving...')
            #     cancellation_ratio_list, min_convergence_list, mean_convergence_list = model.evolve()
            # #     import sys
            # #     sys.exit()
            # continue
            
            if args.optimizer == 'muon':
                for opt in optimizers:
                    opt.zero_grad()
            else:
                optimizer.zero_grad()
            
            # Mixed Precision Training forward pass
            if args.use_amp:
                with autocast(device.type):
                    output = model(data)
                    loss = criterion(output, target)
                
                # Mixed Precision Training backward pass
                scaler.scale(loss).backward()
                if args.mask_grad:
                    apply_conv2d_cht_grad_mask(model)
                raw_model.call_mlp_scheduler()  # sparse MLP
                if args.optimizer == 'muon':
                    for opt in optimizers:
                        scaler.step(opt)
                else:
                    scaler.step(optimizer)
                scaler.update()
            else:
                # Standard precision training
                output = model(data)
                loss = criterion(output, target)
                if args.use_lora and args.lora_loss_alignment:
                    alignment_loss = get_alignment_loss(model)
                    new_loss = loss + args.lora_align_loss_weight * alignment_loss
                    new_loss.backward()
                else:
                    loss.backward()
                if args.mask_grad:
                    apply_conv2d_cht_grad_mask(model)
                raw_model.call_mlp_scheduler()  # sparse MLP
                if args.optimizer == 'muon':
                    for opt in optimizers:
                        opt.step()
                else:
                    optimizer.step()
            
            raw_model.mlp_wrapped_step()  # sparse MLP
            
            running_loss += loss.item()
            
            # Calculate training accuracy
            _, predicted = torch.max(output.data, 1)
            train_total += target.size(0)
            train_correct += (predicted == target).sum().item()
        
        if args.optimizer == 'muon':
            for sch in schedulers:
                sch.step()
        else:
            scheduler.step()
        if process_id == 0:
            if args.optimizer == 'muon':
                print(f"Learning rate (muon): {optimizers[0].param_groups[0]['lr']}")
            else:
                print(f"Learning rate: {optimizer.param_groups[0]['lr']}")

        avg_train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total
        
        # Record training history
        train_loss_history.append(avg_train_loss)
        train_acc_history.append(train_accuracy)
        
        # --- Validation phase ---

        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        
        with torch.no_grad():
            for data, target in val_loader:
                data, target = data.to(device), target.to(device)
                
                # Use autocast for validation if AMP is enabled
                if args.use_amp:
                    with autocast(device.type):
                        output = model(data)
                        loss = criterion(output, target)
                else:
                    output = model(data)
                    loss = criterion(output, target)
                
                val_loss += loss.item()
                
                _, predicted = torch.max(output.data, 1)
                val_total += target.size(0)
                val_correct += (predicted == target).sum().item()
        
        val_accuracy = 100 * val_correct / val_total
        avg_val_loss = val_loss / len(val_loader)
        
        # Record validation history
        val_acc_history.append(val_accuracy)
        val_loss_history.append(avg_val_loss)
                
        # Save best models based on both validation accuracy and validation loss
        # Track best model by accuracy
        if val_accuracy > best_val_acc:
            best_epoch_acc = epoch + 1
            if (args.distributed and process_id == 0) or (not args.distributed and checkpoint):
                checkpoint_filename = f'{checkpoint}/process{process_id}-best-acc.pth'
                if args.optimizer == 'muon':
                    save_checkpoint_for_training(raw_model, optimizers[0], epoch, val_accuracy, avg_val_loss,
                                                args, checkpoint_filename, scaler)
                else:
                    save_checkpoint_for_training(raw_model, optimizer, epoch, val_accuracy, avg_val_loss,
                                                args, checkpoint_filename, scaler)
                if process_id == 0:
                    print(f'New best model (by accuracy) saved! Validation accuracy: {val_accuracy:.2f}% at epoch {best_epoch_acc}')
            best_val_acc = val_accuracy
            best_model_state_acc = deepcopy(raw_model.state_dict())
        
        # Track best model by loss
        if avg_val_loss < best_val_loss:
            best_epoch_loss = epoch + 1
            if (args.distributed and process_id == 0) or (not args.distributed and checkpoint):
                checkpoint_filename = f'{checkpoint}/process{process_id}-best-loss.pth'
                # save_checkpoint(model, optimizer, epoch, val_accuracy, avg_val_loss,
                #               args, checkpoint_filename)
                if process_id == 0:
                    print(f'New best model (by loss) saved! Validation loss: {avg_val_loss:.4f} at epoch {best_epoch_loss}')
            best_val_loss = avg_val_loss
            best_model_state_loss = deepcopy(raw_model.state_dict())
        
        # --- Test phase ---
        model.eval()
        test_correct = 0
        test_total = 0
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                
                # Use autocast for testing if AMP is enabled
                if args.use_amp:
                    with autocast(device.type):
                        output = model(data)
                else:
                    output = model(data)
                
                _, predicted = torch.max(output.data, 1)
                test_total += target.size(0)
                test_correct += (predicted == target).sum().item()
        
        test_accuracy = 100 * test_correct / test_total
        test_acc_history.append(test_accuracy)
        
        if process_id == 0:
            print(f'Epoch {epoch+1}/{num_epochs}:')
            print(f'  Training Loss: {avg_train_loss:.4f}, Training Accuracy: {train_accuracy:.2f}%')
            print(f'  Validation Loss: {avg_val_loss:.4f}, Validation Accuracy: {val_accuracy:.2f}%')
            print(f'  Test Accuracy: {test_accuracy:.2f}%')
            print('-' * 50)

        # --- Evolution ---
        evolve_es = args.evolve_es > 0 and epoch >= args.num_epochs * args.evolve_es

        if raw_model.cht_config.link_update_ratio != 0. and not evolve_es:
            with torch.no_grad():
                if process_id == 0:
                    print('\nEvolving...')

                num_active, num_all = 0, 0
                # NOTE (distributed safety): the evolution is stochastic (regrow
                # uses torch.rand / torch.multinomial). If it runs independently
                # on every rank, the masks diverge, models silently drift apart,
                # and eventually one rank raises (an assert or a multinomial
                # RuntimeError) while the others block on the next collective ->
                # NCCL timeout. So compute it on rank 0 only, then broadcast the
                # resulting masks/weights to all ranks via sync_masks().
                if not args.distributed or process_id == 0:
                    weight_momentum_by_param = None
                    if args.remove_method == 'mwm':
                        if args.mwm_option == 'b12' or args.mwm_option.endswith('-grad'):
                            if args.optimizer == 'muon':
                                weight_momentum_by_param = _weight_gradient_by_param_union(optimizers)
                            else:
                                weight_momentum_by_param = _weight_gradient_by_param_union(optimizer)
                            assert weight_momentum_by_param is not None
                        elif args.optimizer == 'muon':
                            weight_momentum_by_param = _weight_momentum_by_param_union(optimizers)
                        else:
                            weight_momentum_by_param = _weight_momentum_by_param_union(optimizer)

                    # remove - perc - regrow loop
                    if args.percolation:
                        raw_model.remove(weight_momentum_by_param)
                        raw_model.percolate(verbose=(process_id == 0))
                        num_active, num_all = raw_model.regrow()
                    else:
                        num_active, num_all = raw_model.evolve(weight_momentum_by_param)

                    # # remove - regrow - perc - regrow loop
                    # model.remove()
                    # model.regrow()
                    # if args.percolation:
                    #     model.percolate(verbose=(process_id == 0))
                    # num_active, num_all = model.regrow()

                # Propagate rank-0's evolved topology to every rank and keep the
                # printed counts consistent.
                if args.distributed:
                    dist.barrier()
                    raw_model.sync_masks(src=0)
                    counts = torch.tensor([num_active, num_all], device=device, dtype=torch.long)
                    dist.broadcast(counts, src=0)
                    num_active, num_all = int(counts[0].item()), int(counts[1].item())
                    dist.barrier()

                if args.optimizer == 'muon':
                    target_optimizer = None
                    for opt in optimizers:
                        if isinstance(opt, SingleDeviceMuon):
                            target_optimizer = opt
                            break
                else:
                    target_optimizer = optimizer

                if target_optimizer is not None:
                    if args.optimizer_behavior == 'reset':
                        reset_momentum(target_optimizer, [w for w, _ in raw_model.get_weight_mask_list()])
                        if process_id == 0:
                            print('[INFO] Reset momentum')
                    elif args.optimizer_behavior == 'mask':
                        mask_momentum(target_optimizer, raw_model.get_weight_mask_list())
                        if process_id == 0:
                            print('[INFO] Mask momentum')
                
                if process_id == 0:
                    print(f'active weights: {num_active} / {num_all}')
                    sparsity = (1 - num_active / num_all) * 100
                    print(f'sparsity: {sparsity:.2f}%')
                
    
        # --- Rolling resume checkpoint: persist this fully-completed epoch ---
        # Written after evolve so the saved masks/weights match the exact state
        # from which epoch (epoch + 1) should continue.
        if resume_path is not None and (not args.distributed or process_id == 0):
            train_state = {
                'best_val_acc': best_val_acc,
                'best_val_loss': best_val_loss,
                'best_epoch_acc': best_epoch_acc,
                'best_epoch_loss': best_epoch_loss,
                'best_model_state_acc': best_model_state_acc,
                'best_model_state_loss': best_model_state_loss,
                'histories': {
                    'val_acc_history': val_acc_history,
                    'val_loss_history': val_loss_history,
                    'train_loss_history': train_loss_history,
                    'train_acc_history': train_acc_history,
                    'test_acc_history': test_acc_history,
                },
            }
            save_resume_checkpoint(
                str(resume_path), raw_model, opt_list, sch_list, scaler, epoch, args, train_state)
            if process_id == 0:
                print(f'[INFO] Saved resume checkpoint at epoch {epoch + 1} -> {resume_path}')
        if args.distributed:
            dist.barrier()

    # Save last epoch model
    if (args.distributed and process_id == 0) or (not args.distributed and checkpoint):
        checkpoint_filename = f'{checkpoint}/process{process_id}-last-{val_accuracy:.2f}.pth'
        if args.optimizer == 'muon':
            save_checkpoint_for_training(raw_model, optimizers[0], num_epochs-1, val_accuracy, avg_val_loss,
                                         args, checkpoint_filename, scaler)
        else:
            save_checkpoint_for_training(raw_model, optimizer, num_epochs-1, val_accuracy, avg_val_loss,
                                         args, checkpoint_filename, scaler)
        
    # Load best model for testing
    model_best_acc = deepcopy(raw_model)
    model_best_acc.load_state_dict(best_model_state_acc)
    model_best_loss = deepcopy(raw_model)
    model_best_loss.load_state_dict(best_model_state_loss)

    model_best_acc.best_val_accuracy = best_val_acc
    model_best_acc.best_epoch = best_epoch_acc
    model_best_acc.val_acc_history = val_acc_history
    model_best_acc.val_loss_history = val_loss_history
    model_best_acc.train_loss_history = train_loss_history
    model_best_acc.train_acc_history = train_acc_history
    model_best_acc.test_acc_history = test_acc_history
    model_best_loss.best_val_accuracy = best_val_acc
    model_best_loss.best_epoch = best_epoch_loss
    model_best_loss.val_acc_history = val_acc_history
    model_best_loss.val_loss_history = val_loss_history
    model_best_loss.train_loss_history = train_loss_history
    model_best_loss.train_acc_history = train_acc_history
    model_best_loss.test_acc_history = test_acc_history
    
    return model_best_acc, model_best_loss


def test_model(model, test_loader, args, process_id=0, gpu=None):
    if gpu is not None:
        device = torch.device(f'cuda:{gpu}')
    else:
        device = torch.device('cpu')
    model.eval()
    
    correct = 0
    total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            output = model(data)
            _, predicted = torch.max(output, 1)
            total += target.size(0)
            correct += (predicted == target).sum().item()
    
    test_accuracy = 100 * correct / total
    model.test_accuracy = test_accuracy
    return test_accuracy


def train_single_model(args: Args, process_id: int = 0, checkpoint_path: str = None):
    # Resolve checkpoint path early so all logs are captured.
    if checkpoint_path:
        checkpoint = checkpoint_path
    elif args.checkpoint:
        checkpoint = args.checkpoint
    else:
        checkpoint = None

    # setup_output_logging(checkpoint)

    # Parse GPU from args.gpus
    device = None
    if torch.cuda.is_available():
        if args.gpus == '':
            # Use all available GPUs, select based on process_id
            gpu_devices = list(range(torch.cuda.device_count()))
        else:
            # Use specified GPU list
            gpu_devices = list(map(int, args.gpus))
        num_gpus = len(gpu_devices)
        gpu = gpu_devices[process_id % num_gpus]
        print(f'[Process {process_id}] Using GPU {gpu} ({torch.cuda.get_device_name(gpu)})')
        device = torch.device(f'cuda:{gpu}')
    else:
        gpu = None  # Use CPU
        print(f'[Process {process_id}] Using CPU')
        device = torch.device('cpu')
    
    # seed = args.seed + process_id  # Use different seed for each process
    seed = args.seed if args.distributed else args.seed + process_id
    print(f"[INFO] Using seed: {seed} for process {process_id}")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # torch.use_deterministic_algorithms(True)
    
    num_classes = {
        'MNIST': 10,
        'FashionMNIST': 10,
        'CIFAR10': 10,
        'CIFAR100': 100,
        'IMAGENET': 1000,
        'IMAGENET100': 100,
        'IN100': 100,
        'TINY': 200
    }[args.dataset.upper()]
    
    # Create CHT configuration
    cht_config = CHTConfig(**{field.name: getattr(args, field.name) for field in fields(CHTConfig)})
    
    if args.model_type == 'VGG16_CIFAR_BN':
        model = models.VGG16_CIFAR_BN(cht_config, num_classes)
    elif args.model_type == 'ResNet18':
        model = models.ResNet18(cht_config, num_classes)
    elif args.model_type == 'ResNet50':
        model = models.ResNet50(cht_config, num_classes)
    elif args.model_type == 'ResNet50_CIFAR':
        model = models.ResNet50_CIFAR(cht_config, num_classes)
    elif args.model_type == 'ResNet152':
        model = models.ResNet152(cht_config, num_classes)
    else:
        raise ValueError(f"Unsupported model type: {args.model_type}.")

    # Fixed-topology retrain: overlay masks from a trained checkpoint onto the
    # freshly-initialized model and freeze the topology (keep only the structure).
    if getattr(args, 'topology_ckpt', ''):
        load_topology_and_reinit(model, args.topology_ckpt, process_id=process_id)

    # train_loader, val_loader, test_loader = load_data(args.dataset, args.batch_size, seed, process_id)
    world_size = int(os.environ['WORLD_SIZE']) if args.distributed else 1
    per_gpu_batch_size = args.batch_size // world_size
    train_loader, val_loader, test_loader, train_sampler = load_data(
        args.dataset, per_gpu_batch_size, seed, process_id,
        distributed=args.distributed, world_size=world_size
    )
    model.init_mlp_scheduler(len(train_loader), args.num_epochs, args.dataset, per_gpu_batch_size)
    model = model.to(device)
    if args.distributed:
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
        model = DDP(model, device_ids=[process_id])
        # Make sure every rank starts from an identical sparse topology.
        model.module.sync_masks(src=0)

    # Handle checkpoint path
    if checkpoint is not None:
        print(f'[INFO] Will resume training from checkpoint: {checkpoint}')
    else:
        print('[INFO] No checkpoint directory specified, checkpoints will not be saved')
    
    model_best_acc, model_best_loss = train_model(
        model,
        train_loader, 
        val_loader,
        test_loader,
        num_epochs=args.num_epochs, 
        learning_rate=args.learning_rate,
        glia_learning_rate=args.glia_learning_rate,
        device=device,
        args=args,
        process_id=process_id,
        checkpoint=checkpoint,
        train_sampler=train_sampler
    )
    
    test_accuracy_acc = test_model(model_best_acc, test_loader, args, process_id, gpu)
    test_accuracy_loss = test_model(model_best_loss, test_loader, args, process_id, gpu)

    return {
        'acc_based': {
            'test_accuracy': test_accuracy_acc,
            'best_val_accuracy': model_best_acc.best_val_accuracy,
            'best_epoch': model_best_acc.best_epoch,
            'val_acc_history': model_best_acc.val_acc_history,
            'val_loss_history': model_best_acc.val_loss_history,
            'train_loss_history': model_best_acc.train_loss_history,
            'train_acc_history': model_best_acc.train_acc_history,
            'test_acc_history': model_best_acc.test_acc_history
        },
        'loss_based': {
            'test_accuracy': test_accuracy_loss,
            'best_val_accuracy': model_best_loss.best_val_accuracy,
            'best_epoch': model_best_loss.best_epoch,
            'val_acc_history': model_best_loss.val_acc_history,
            'val_loss_history': model_best_loss.val_loss_history,
            'train_loss_history': model_best_loss.train_loss_history,
            'train_acc_history': model_best_loss.train_acc_history,
            'test_acc_history': model_best_loss.test_acc_history
        }
    }

def get_alignment_loss(model):
    aloss_total = torch.tensor(0.0, device=next(model.parameters()).device)

    for m in model.modules():
        if isinstance(m, Conv2d_CHT) and hasattr(m, 'aloss'):
            aloss_total += m.aloss

    return aloss_total
