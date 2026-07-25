"""
Utility functions and classes for the CHT-CNN project
"""

import os
import torch
import random
import numpy as np
from torch.utils.data import Dataset
from PIL import Image
from datetime import datetime


class TinyImageNetDataset(Dataset):
    """
    Tiny ImageNet dataset loader
    Supports train, validation, and test modes
    """
    def __init__(self, root_dir, split='train', transform=None):
        """
        Args:
            root_dir: Dataset root directory
            split: 'train', 'val', 'test'
            transform: Image transformations
        """
        self.root_dir = root_dir
        self.split = split
        self.transform = transform
        
        # Create class to index mapping
        self.class_to_idx = {}
        self.idx_to_class = {}
        
        if split == 'train':
            self._load_train_data()
        elif split == 'val':
            self._load_val_data()
        elif split == 'test':
            self._load_test_data()
        else:
            raise ValueError(f"Unsupported split: {split}")
    
    def _load_train_data(self):
        """Load training data"""
        self.images = []
        self.labels = []
        
        train_dir = os.path.join(self.root_dir, 'train')
        class_dirs = sorted(os.listdir(train_dir))
        
        for class_idx, class_name in enumerate(class_dirs):
            self.class_to_idx[class_name] = class_idx
            self.idx_to_class[class_idx] = class_name
            
            class_dir = os.path.join(train_dir, class_name, 'images')
            if os.path.exists(class_dir):
                image_files = [f for f in os.listdir(class_dir) if f.endswith('.JPEG')]
                for image_file in image_files:
                    image_path = os.path.join(class_dir, image_file)
                    self.images.append(image_path)
                    self.labels.append(class_idx)
    
    def _load_val_data(self):
        """Load validation data"""
        self.images = []
        self.labels = []
        
        # Read validation annotations file
        val_annotations_file = os.path.join(self.root_dir, 'val', 'val_annotations.txt')
        if not os.path.exists(val_annotations_file):
            raise FileNotFoundError(f"Validation annotations file not found: {val_annotations_file}")
        
        # Parse annotations file manually
        annotations = []
        unique_classes = set()
        
        with open(val_annotations_file, 'r') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) >= 2:
                    filename = parts[0]
                    class_id = parts[1]
                    annotations.append((filename, class_id))
                    unique_classes.add(class_id)
        
        # Create class mapping
        unique_classes = sorted(list(unique_classes))
        for class_idx, class_name in enumerate(unique_classes):
            self.class_to_idx[class_name] = class_idx
            self.idx_to_class[class_idx] = class_name
        
        # Load images and labels
        val_images_dir = os.path.join(self.root_dir, 'val', 'images')
        for filename, class_id in annotations:
            image_path = os.path.join(val_images_dir, filename)
            if os.path.exists(image_path):
                self.images.append(image_path)
                self.labels.append(self.class_to_idx[class_id])
    
    def _load_test_data(self):
        """Load test data (no labels)"""
        self.images = []
        self.labels = []  # Test set has no labels, set to -1
        
        test_images_dir = os.path.join(self.root_dir, 'test', 'images')
        if os.path.exists(test_images_dir):
            image_files = [f for f in os.listdir(test_images_dir) if f.endswith('.JPEG')]
            for image_file in image_files:
                image_path = os.path.join(test_images_dir, image_file)
                self.images.append(image_path)
                self.labels.append(-1)  # Test set labels set to -1
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        image_path = self.images[idx]
        label = self.labels[idx]
        
        # Load image
        image = Image.open(image_path).convert('RGB')
        
        if self.transform:
            image = self.transform(image)
        
        return image, label


class ImageNet100Dataset(Dataset):
    """ImageNet-100 loader for the HuggingFace parquet format.

    Expects ``root_dir/data`` to contain shards named ``train-*.parquet`` and
    ``validation-*.parquet``. Each row has an ``image`` column (HF Image
    feature: a struct with ``bytes``/``path``) and an integer ``label`` in
    [0, 99]. Images are decoded lazily in ``__getitem__`` so the raw bytes stay
    in Arrow's (fork-shared) buffers instead of being copied into Python.
    """

    def __init__(self, root_dir, split='train', transform=None):
        import glob

        self.transform = transform
        data_dir = os.path.join(str(root_dir), 'data')

        if split == 'train':
            pattern = os.path.join(data_dir, 'train-*.parquet')
        elif split in ('val', 'validation', 'test'):
            pattern = os.path.join(data_dir, 'validation-*.parquet')
        else:
            raise ValueError(f"Unknown split for ImageNet-100: {split}")

        files = sorted(glob.glob(pattern))
        if not files:
            raise FileNotFoundError(
                f"No parquet shards matched {pattern}. "
                f"Point DISK_BASE/data at the imagenet-100 folder."
            )

        try:
            import pyarrow.parquet as pq
            import pyarrow as pa
        except ImportError as e:
            raise ImportError(
                "ImageNet-100 loading requires pyarrow (pip install pyarrow)."
            ) from e

        table = pa.concat_tables(
            [pq.read_table(f, columns=['image', 'label']) for f in files]
        )
        # Keep the Arrow columns; scalars are decoded on demand in __getitem__.
        self.image_col = table.column('image')
        self.label_col = table.column('label')
        self._len = table.num_rows

    def __len__(self):
        return self._len

    def __getitem__(self, idx):
        import io

        rec = self.image_col[idx].as_py()   # {'bytes': b'...', 'path': ...}
        label = int(self.label_col[idx].as_py())

        if isinstance(rec, dict):
            img_bytes = rec.get('bytes')
            img_path = rec.get('path')
        else:
            img_bytes, img_path = rec, None

        if img_bytes is not None:
            image = Image.open(io.BytesIO(img_bytes)).convert('RGB')
        elif img_path is not None:
            image = Image.open(img_path).convert('RGB')
        else:
            raise ValueError(f"ImageNet-100 row {idx} has no image bytes/path")

        if self.transform:
            image = self.transform(image)

        return image, label


class DatasetWrapper(Dataset):
    """
    Wrapper for a dataset to add a transform
    """
    def __init__(self, subset: Dataset, transform=None):
        self.subset = subset
        self.transform = transform
    
    def __len__(self):
        return len(self.subset)
    
    def __getitem__(self, idx):
        x, y = self.subset[idx]
        if self.transform:
            x = self.transform(x)
        return x, y


def save_checkpoint_for_training(model, optimizer, epoch, val_acc, val_loss, args, checkpoint_path, scaler=None):
    """
    Save training checkpoint including model state, optimizer state, training progress, random state, etc.
    
    Args:
        model: Model
        optimizer: Optimizer
        epoch: Current epoch
        val_acc: Current validation accuracy
        val_loss: Current validation loss
        args: Training arguments
        checkpoint_path: Checkpoint save path
        scaler: GradScaler for Mixed Precision Training, optional
    """
    # Save random state
    random_state = random.getstate()
    numpy_state = np.random.get_state()
    torch_state = torch.get_rng_state()
    cuda_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    
    # Prepare checkpoint data
    checkpoint = {
        # Model and optimizer state
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        
        # Training progress
        'epoch': epoch,
        'val_acc': val_acc,
        'val_loss': val_loss,
        
        # Training arguments
        'args': args,
        
        # Random state
        'random_state': random_state,
        'numpy_state': numpy_state,
        'torch_state': torch_state,
        'cuda_state': cuda_state,
        
        # Model configuration
        'model_config': {
            'model_type': model.__class__.__name__,
            'cht_config': model.cht_config,
            'num_classes': getattr(model, 'num_classes', 10)
        },
        
        # Mixed Precision Training state
        'scaler_state_dict': scaler.state_dict() if scaler is not None else None,
        
        # Checkpoint
        'timestamp': datetime.now().isoformat()
    }
    
    # Save checkpoint
    torch.save(checkpoint, checkpoint_path)


def load_checkpoint_for_training(checkpoint_path, model, optimizer=None, args=None, scaler=None):
    """
    Load training checkpoint
    
    Args:
        checkpoint_path: Checkpoint file path
        model: Model (for loading state)
        optimizer: Optimizer (for loading state), optional
        args: Training arguments, optional
        scaler: GradScaler for Mixed Precision Training, optional
        
    Returns:
        tuple: (epoch, val_acc, val_loss, model_config)
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f'Checkpoint file not found: {checkpoint_path}')
    
    print(f'[INFO] Loading training checkpoint from: {checkpoint_path}')
    
    # Load checkpoint with weights_only=False for compatibility with custom objects
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    
    # Load model state with strict=False to handle missing keys
    missing_keys, unexpected_keys = model.load_state_dict(checkpoint['model_state_dict'], strict=False)
    if missing_keys:
        print(f'[WARNING] Missing keys when loading model: {missing_keys}')
    if unexpected_keys:
        print(f'[WARNING] Unexpected keys when loading model: {unexpected_keys}')
    
    # Load optimizer state if provided
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    # Load scaler state if provided
    if scaler is not None and 'scaler_state_dict' in checkpoint and checkpoint['scaler_state_dict'] is not None:
        scaler.load_state_dict(checkpoint['scaler_state_dict'])
        print('[INFO] Loaded GradScaler state')
    
    # Restore random state if provided
    if 'random_state' in checkpoint:
        random.setstate(checkpoint['random_state'])
    if 'numpy_state' in checkpoint:
        np.random.set_state(checkpoint['numpy_state'])
    if 'torch_state' in checkpoint:
        torch.set_rng_state(checkpoint['torch_state'])
    if 'cuda_state' in checkpoint and checkpoint['cuda_state'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(checkpoint['cuda_state'])
    
    # Extract training progress information
    epoch = checkpoint.get('epoch', 0)
    val_acc = checkpoint.get('val_acc', 0.0)
    val_loss = checkpoint.get('val_loss', float('inf'))
    
    # Extract model configuration information
    model_config = checkpoint.get('model_config', {})
    
    print(f'[INFO] Resuming from epoch {epoch + 1}')
    print(f'[INFO] Validation accuracy: {val_acc:.2f}%')
    print(f'[INFO] Validation loss: {val_loss:.4f}')
    
    return epoch, val_acc, val_loss, model_config
