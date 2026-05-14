#!/usr/bin/env python3
"""
Checkpoint Manager - Unified checkpoint management tool
Using Fire library to provide CLI interface, supporting clean, display and collect functions
"""

import sys
import shutil
import json
import math
import re
import statistics
from datetime import datetime
from pathlib import Path
from typing import Optional
import fire
import torch
import matplotlib.pyplot as plt
# from config import STORAGE_DIR
from config import CKPT_DIR
STORAGE_DIR = CKPT_DIR


def parse_timestamp(timestamp_str):
    """Parse timestamp string to datetime object"""
    try:
        # Add current year to avoid deprecation warning
        current_year = datetime.now().year
        return datetime.strptime(f'{current_year}{timestamp_str}', '%Y%m%d%H%M')
    except ValueError:
        print(f'Error: Invalid timestamp format, should be MMDDHHMM format, e.g.: 08051203')
        sys.exit(1)


def is_completed_checkpoint(checkpoint_path):
    """Check if checkpoint is completed (by checking if summary.json exists)"""
    if isinstance(checkpoint_path, str):
        checkpoint_path = Path(checkpoint_path)
    elif hasattr(checkpoint_path, 'name'):
        # If it's a Path object, use it directly
        pass
    else:
        return False
    
    # Check if summary.json exists in the checkpoint directory
    summary_file = checkpoint_path / 'summary.json'
    return summary_file.exists()


def get_checkpoint_time(dirname):
    """Extract timestamp from directory name"""
    # Directory name format: MMDDHHMM_...
    time_part = dirname.split('_')[0]
    try:
        # Add current year to avoid deprecation warning
        current_year = datetime.now().year
        return datetime.strptime(f'{current_year}{time_part}', '%Y%m%d%H%M')
    except ValueError:
        return None


def find_checkpoints_by_tag(checkpoints_dir, tag):
    """Find checkpoints containing the specified tag"""
    matching_checkpoints = []
    
    if not checkpoints_dir.exists():
        print(f'Error: Checkpoints directory does not exist: {checkpoints_dir}')
        sys.exit(1)
    
    for item in checkpoints_dir.iterdir():
        if not item.is_dir():
            continue
            
        # Check if the tag is contained in the directory name
        if tag.lower() in item.name.lower():
            matching_checkpoints.append(item)
    
    return matching_checkpoints


def find_checkpoints_to_delete(checkpoints_dir, from_time, to_time, delete_all=False, tag=None):
    """Find checkpoints to delete within the specified time range or by tag"""
    to_delete = []
    
    if not checkpoints_dir.exists():
        print(f'Error: Checkpoints directory does not exist: {checkpoints_dir}')
        sys.exit(1)
    
    # If tag is specified, use tag-based search
    if tag is not None:
        return find_checkpoints_by_tag(checkpoints_dir, tag)
    
    for item in checkpoints_dir.iterdir():
        if not item.is_dir():
            continue
            
        checkpoint_time = get_checkpoint_time(item.name)
        if checkpoint_time is None:
            print(f'Warning: Cannot parse timestamp from directory name: {item.name}')
            continue
            
        # Check within time range with open bounds
        if from_time is not None and checkpoint_time < from_time:
            continue
        if to_time is not None and checkpoint_time > to_time:
            continue
        # Defer completion filter to caller via flags (handled later in main)
        to_delete.append(item)
    
    return to_delete


def confirm_deletion(files_to_delete):
    """Ask user to confirm deletion operation"""
    if not files_to_delete:
        print('No files found to delete')
        return False
    
    print(f'\nAbout to delete the following {len(files_to_delete)} checkpoint directories:')
    print('=' * 50)
    for file_path in files_to_delete:
        print(f'  {file_path.name}')
    print('=' * 50)
    
    # First confirmation
    print('\nPlease type "clean" to confirm deletion:')
    first_confirm = input().strip()
    if first_confirm != 'clean':
        print('Operation cancelled')
        return False
    
    # Second confirmation
    print('\nPlease type "clean" again to confirm deletion:')
    second_confirm = input().strip()
    if second_confirm != 'clean':
        print('Operation cancelled')
        return False
    
    return True


def clean(from_time=None, to_time=None, all=False, tag=None):
    """
    Clean checkpoints that meet the specified conditions
    
    Args:
        from_time: Start timestamp (MMDDHHMM format), delete checkpoints from this time (inclusive)
        to_time: End timestamp (MMDDHHMM format), delete checkpoints up to this time (inclusive)
        all: If True, delete all checkpoints in the range; if False (default), only delete incomplete ones
        tag: Tag to search for in checkpoint names. Will find all checkpoints containing this tag.
    """
    # Parse timestamps
    from_dt = parse_timestamp(from_time) if from_time else None
    to_dt = parse_timestamp(to_time) if to_time else None
    
    # Validate that tag mode is not used with time-based arguments
    if tag is not None and (from_dt is not None or to_dt is not None):
        print('Error: --tag cannot be used with --from or --to')
        sys.exit(1)
    
    # Validate time range if both provided
    if from_dt is not None and to_dt is not None and from_dt > to_dt:
        print('Error: --from time must be earlier than or equal to --to time')
        sys.exit(1)
    
    # Display search information
    if tag is not None:
        print(f'Tag search mode: searching for checkpoints containing "{tag}"')
    elif from_dt is None and to_dt is None:
        print('Time range: all time')
    else:
        left = from_dt.strftime('%m/%d %H:%M') if from_dt is not None else '-inf'
        right = to_dt.strftime('%m/%d %H:%M') if to_dt is not None else '+inf'
        print(f'Time range: {left} to {right}')
    
    # Determine checkpoints directory path
    checkpoints_dir = Path(STORAGE_DIR) / 'checkpoints'
    
    # Find checkpoints to delete
    candidates = find_checkpoints_to_delete(checkpoints_dir, from_dt, to_dt, all, tag)

    # Apply completion status filter
    if tag is not None:
        # For tag-based search, include all matching checkpoints
        files_to_delete = candidates
    elif all:
        # If --all is True, delete all checkpoints in the range
        files_to_delete = candidates
    else:
        # Default behavior: only delete incomplete checkpoints (no summary.json)
        files_to_delete = [p for p in candidates if not is_completed_checkpoint(p)]
    
    # Sort files by name for consistent display order
    files_to_delete.sort(key=lambda x: x.name)
    
    # Show deletion mode
    if tag is not None:
        mode = f'tag-based (containing "{tag}")'
    else:
        if all:
            mode = 'all'
        else:
            mode = 'incomplete'
    print(f'Deletion mode: {mode} checkpoints')
    
    # Confirm deletion
    if confirm_deletion(files_to_delete):
        # Execute deletion
        deleted_count = 0
        for file_path in files_to_delete:
            try:
                shutil.rmtree(file_path)
                print(f'Deleted: {file_path.name}')
                deleted_count += 1
            except Exception as e:
                print(f'Failed to delete {file_path.name}: {e}')
        
        print(f'\nDeletion completed, deleted {deleted_count} checkpoint directories')
    else:
        print('Operation cancelled')


def parse_timestamp_for_table(ts_str):
    """Parse timestamp string in mmddHHMM format"""
    try:
        # Parse the timestamp string
        month = int(ts_str[:2])
        day = int(ts_str[2:4])
        hour = int(ts_str[4:6])
        minute = int(ts_str[6:8])
        
        # Create datetime object (assuming current year)
        current_year = datetime.now().year
        dt = datetime(current_year, month, day, hour, minute)
        return dt
    except (ValueError, IndexError):
        raise ValueError(f"Invalid timestamp format: {ts_str}. Expected format: mmddHHMM")


def extract_timestamp_from_folder(folder_name):
    """Extract timestamp from folder name"""
    # Extract the timestamp part (first 8 characters before underscore)
    match = re.match(r'^(\d{8})_', folder_name)
    if match:
        return match.group(1)
    return None


def is_checkpoint_after_timestamp(folder_name, target_ts):
    """Check if checkpoint folder timestamp is not earlier than target timestamp"""
    # When no target timestamp is provided, accept all checkpoints
    if target_ts is None:
        return True
    folder_ts = extract_timestamp_from_folder(folder_name)
    if not folder_ts:
        return False
    
    try:
        folder_dt = parse_timestamp_for_table(folder_ts)
        return folder_dt >= target_ts
    except ValueError:
        return False


def load_summary_json(checkpoint_path):
    """Load and parse summary.json from checkpoint directory"""
    summary_file = Path(checkpoint_path) / 'summary.json'
    if not summary_file.exists():
        return None
    
    try:
        with open(summary_file, 'r') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError):
        return None


def format_float(value, precision=3):
    """Format float value with specified precision"""
    if value is None:
        return "N/A"
    return f"{value:.{precision}f}"


def format_acc_pm_se(acc, se):
    """Format average acc and standard error as acc±se with two decimals."""
    if acc is None or se is None:
        return 'N/A'
    return f'{acc:.2f}±{se:.2f}'


def _aae_mean_and_se_from_history_lists(history_lists, max_epochs=None):
    """
    AAE: for each run, mean of that run's accuracy series (sum / len).
    If max_epochs is set, only the first max_epochs entries of each series are used.
    Report grand mean and SE across runs (same pstdev/sqrt(n) convention as experiments.py).
    """
    if not history_lists:
        return None, None
    per_run_means = []
    for hist in history_lists:
        if not hist:
            continue
        if max_epochs is not None:
            hist = hist[:max_epochs]
        if not hist:
            continue
        per_run_means.append(sum(hist) / len(hist))
    if not per_run_means:
        return None, None
    avg = sum(per_run_means) / len(per_run_means)
    if len(per_run_means) == 1:
        return avg, 0.0
    se = statistics.pstdev(per_run_means) / math.sqrt(len(per_run_means))
    return avg, se


def print_table(checkpoints_data):
    """Print checkpoint data in a formatted table"""
    if not checkpoints_data:
        print("No checkpoints found matching the criteria.")
        return
    
    # Define column headers (very short names)
    headers = [
        'Checkpoint',
        'Tag',
        'Acc±SE',
        'AAE-valid',
        'AAE-100',
    ]

    # Fixed column widths to ensure table fits (Acc±SE column fits e.g. 0.950±0.012)
    col_widths = [30, 30, 18, 14, 14]
    
    # Print header
    header_line = " | ".join(f"{header:<{width}}" for header, width in zip(headers, col_widths))
    print(header_line)
    print("-" * len(header_line))
    
    # Print data rows
    for data in checkpoints_data:
        # Truncate long checkpoint names
        checkpoint_name = data['name']
        if len(checkpoint_name) > 30:
            checkpoint_name = checkpoint_name[:27] + "..."
        
        acc_se = f"{data['acc_avg_test_acc']}±{data['acc_std_error']}"
        row = [
            checkpoint_name,
            str(data['tag']),
            acc_se,
            str(data['aae_valid_pm_se']),
            str(data['aae_100_pm_se']),
        ]
        row_line = " | ".join(f"{cell:<{width}}" for cell, width in zip(row, col_widths))
        print(row_line)


def table(timestamp=None, summary=False):
    """
    Generate checkpoint summary table
    
    Args:
        timestamp: Timestamp (mmddHHMM format, e.g. 08051203)
        summary: Whether to read from summary folder instead of checkpoints folder
    """
    # Parse timestamp
    if timestamp is None:
        target_ts = None
    else:
        try:
            target_ts = parse_timestamp_for_table(timestamp)
        except ValueError as e:
            print(f'Error: {e}')
            return 1
    
    # Choose directory based on summary flag
    if summary:
        data_dir = Path(STORAGE_DIR) / "summaries"
        data_type = "summary"
    else:
        data_dir = Path(STORAGE_DIR) / "checkpoints"
        data_type = "checkpoint"
    
    if not data_dir.exists():
        print(f"Error: {data_type.capitalize()} directory '{data_dir}' not found.")
        return 1
    
    # Find matching checkpoints
    checkpoints_data = []
    
    for folder in data_dir.iterdir():
        if not folder.is_dir():
            continue
            
        folder_name = folder.name
        
        # Check if checkpoint is after the specified timestamp
        if not is_checkpoint_after_timestamp(folder_name, target_ts):
            continue
        
        # Load summary.json
        summary_data = load_summary_json(folder)
        if not summary_data:
            continue
        
        # Extract data
        acc_based = summary_data.get('acc_based', {})
        
        args = summary_data.get('args')
        if isinstance(args, dict):
            tag = args.get('tag', 'N/A')
        else:
            tag = 'N/A'

        histories = summary_data.get('training_histories') or {}
        val_hist = histories.get('val_acc_history') or []
        aae_va_m, aae_va_se = _aae_mean_and_se_from_history_lists(val_hist)
        aae_100_m, aae_100_se = _aae_mean_and_se_from_history_lists(val_hist, max_epochs=100)

        checkpoint_data = {
            'name': folder_name,
            'tag': tag,
            'acc_avg_test_acc': format_float(acc_based.get('average_test_acc'), 2),
            'acc_std_error': format_float(acc_based.get('test_acc_standard_error'), 2),
            'aae_valid_pm_se': format_acc_pm_se(aae_va_m, aae_va_se),
            'aae_100_pm_se': format_acc_pm_se(aae_100_m, aae_100_se),
        }
        
        checkpoints_data.append(checkpoint_data)
    
    # Sort by checkpoint folder name (alphabetically)
    checkpoints_data.sort(key=lambda x: x['name'])
    
    # Print table
    if target_ts is None:
        print(f'{data_type.capitalize()} summaries (all):')
    else:
        print(f"{data_type.capitalize()} summaries after {timestamp} ({target_ts.strftime('%Y-%m-%d %H:%M')}):")
    print()
    print_table(checkpoints_data)


def extract_tag_and_timestamp(folder_name: str, checkpoint_path: Path) -> Optional[tuple]:
    """
    Extract tag from summary.json and timestamp from folder name
    
    Args:
        folder_name: Name of the folder
        checkpoint_path: Path to checkpoint folder
        
    Returns:
        (tag, timestamp) tuple, returns None if parsing fails
    """
    # Split folder name to get timestamp
    parts = folder_name.split('_')
    
    # Check if there are enough parts
    if len(parts) < 1:
        return None
    
    # First part should be an 8-digit timestamp
    if not re.match(r'^\d{8}$', parts[0]):
        return None
    
    timestamp = parts[0]
    
    # Extract tag from summary.json
    summary_json = checkpoint_path / 'summary.json'
    if not summary_json.exists():
        return None
    
    try:
        with open(summary_json, 'r', encoding='utf-8') as f:
            summary_data = json.load(f)
        
        # Look for tag in summary.json
        # Try different possible key names for tag
        tag = None
        possible_tag_keys = ['tag', 'model_tag', 'experiment_tag', 'name', 'experiment_name']
        
        for key in possible_tag_keys:
            if key in summary_data:
                tag = summary_data[key]
                break
        
        # If no tag found in summary.json, return None
        if tag is None:
            return None
        
        return tag, timestamp
        
    except (json.JSONDecodeError, IOError):
        return None


def is_completed_checkpoint_for_collect(checkpoint_path: Path) -> bool:
    """
    Check if checkpoint has completed training
    
    Args:
        checkpoint_path: Path to checkpoint folder
        
    Returns:
        True if checkpoint has completed training, False otherwise
    """
    # Check if summary.json and summary.txt exist
    summary_json = checkpoint_path / 'summary.json'
    summary_txt = checkpoint_path / 'summary.txt'
    
    if not summary_json.exists() or not summary_txt.exists():
        return False
    
    return True


def collect(checkpoint_dir=None, output_dir=None):
    """
    Collect summary files from all completed training checkpoints
    
    Args:
        checkpoint_dir: Path to checkpoint directory (defaults to STORAGE_DIR/checkpoints)
        output_dir: Path to output directory (defaults to STORAGE_DIR/summaries)
    """
    if checkpoint_dir is None:
        checkpoint_dir = Path(STORAGE_DIR) / 'checkpoints'
    if output_dir is None:
        output_dir = Path(STORAGE_DIR) / 'summaries'
    
    checkpoint_path = Path(checkpoint_dir)
    output_path = Path(output_dir)
    
    # Create output directory
    output_path.mkdir(exist_ok=True)
    
    if not checkpoint_path.exists():
        print(f'Error: checkpoint directory {checkpoint_dir} does not exist')
        return
    
    completed_checkpoints = []
    
    # Iterate through all folders in checkpoint directory
    for item in checkpoint_path.iterdir():
        if not item.is_dir():
            continue
            
        folder_name = item.name
        
        # Skip hidden folders
        if folder_name.startswith('.'):
            continue
            
        # Check if checkpoint is completed
        if not is_completed_checkpoint_for_collect(item):
            print(f'Skipping incomplete checkpoint: {folder_name}')
            continue
            
        # Extract tag and timestamp
        result = extract_tag_and_timestamp(folder_name, item)
        if result is None:
            print(f'Cannot parse folder name or extract tag from summary.json: {folder_name}')
            continue
            
        tag, timestamp = result
        completed_checkpoints.append((item, tag, timestamp))
    
    print(f'Found {len(completed_checkpoints)} completed checkpoints')
    
    # Copy summary files
    for checkpoint_path, tag, timestamp in completed_checkpoints:
        # Create target folder name: tag_timestamp
        target_folder_name = f'{tag}_{timestamp}'
        target_path = output_path / target_folder_name
        
        # Create target folder
        target_path.mkdir(exist_ok=True)
        
        # Copy summary.json and summary.txt
        source_json = checkpoint_path / 'summary.json'
        source_txt = checkpoint_path / 'summary.txt'
        target_json = target_path / 'summary.json'
        target_txt = target_path / 'summary.txt'
        
        try:
            shutil.copy2(source_json, target_json)
            shutil.copy2(source_txt, target_txt)
            print(f'Copied: {checkpoint_path.name} -> {target_folder_name}')
        except Exception as e:
            print(f'Copy failed {checkpoint_path.name}: {e}')
    
    print(f'\nComplete! All summary files saved to {output_dir} directory')


def mask(checkpoint_prefix):
    """
    读取指定前缀的checkpoint文件夹中的mask tensor并可视化
    
    Args:
        checkpoint_prefix: checkpoint文件夹的前缀
    """
    # 确定checkpoints目录路径
    checkpoints_dir = Path(STORAGE_DIR) / 'checkpoints'
    
    if not checkpoints_dir.exists():
        print(f'Error: Checkpoints directory does not exist: {checkpoints_dir}')
        return
    
    # 创建figs文件夹（在当前目录的上级目录）
    figs_dir = Path.cwd().parent / 'figs'
    figs_dir.mkdir(exist_ok=True)
    print(f'Created/using figs directory: {figs_dir}')
    
    # 查找具有指定前缀的文件夹
    matching_folders = []
    for item in checkpoints_dir.iterdir():
        if not item.is_dir():
            continue
        if item.name.startswith(checkpoint_prefix):
            matching_folders.append(item)
    
    # 检查是否找到匹配的文件夹
    if not matching_folders:
        print(f'Error: No checkpoint folder found with prefix "{checkpoint_prefix}"')
        return
    
    if len(matching_folders) > 1:
        print(f'Error: Multiple checkpoint folders found with prefix "{checkpoint_prefix}":')
        for folder in matching_folders:
            print(f'  {folder.name}')
        print('Please specify a more specific prefix.')
        return
    
    # 获取唯一的匹配文件夹
    checkpoint_folder = matching_folders[0]
    print(f'Found checkpoint folder: {checkpoint_folder.name}')
    
    # 查找所有以-best-acc.pth结尾的checkpoint文件
    checkpoint_files = []
    for file_path in checkpoint_folder.iterdir():
        if file_path.is_file() and file_path.name.endswith('-best-acc.pth'):
            checkpoint_files.append(file_path)
    
    if not checkpoint_files:
        print(f'Error: No checkpoint files ending with "-best-acc.pth" found in {checkpoint_folder}')
        return
    
    print(f'Found {len(checkpoint_files)} checkpoint files:')
    for file_path in checkpoint_files:
        print(f'  {file_path.name}')
    
    # 读取每个checkpoint文件中的mask tensor
    for checkpoint_file in checkpoint_files:
        print(f'\n--- Reading mask tensors from {checkpoint_file.name} ---')
        
        try:
            # 加载checkpoint文件
            checkpoint = torch.load(checkpoint_file, map_location='cpu', weights_only=False)
            
            # 获取model_state_dict
            if 'model_state_dict' not in checkpoint:
                print(f'Warning: No model_state_dict found in {checkpoint_file.name}')
                continue
            
            model_state_dict = checkpoint['model_state_dict']
            
            # 查找所有mask tensor
            mask_tensors = {}
            for key, value in model_state_dict.items():
                if key.endswith('.mask'):
                    mask_tensors[key] = value
            
            if not mask_tensors:
                print(f'No mask tensors found in {checkpoint_file.name}')
                continue
            
            # 可视化所有mask tensor
            print(f'Found {len(mask_tensors)} mask tensors, creating visualizations...')
            for key, tensor in mask_tensors.items():
                print(f'  Processing {key}:')
                print(f'    Shape: {tensor.shape}')
                print(f'    Dtype: {tensor.dtype}')
                print(f'    Device: {tensor.device}')
                print(f'    True count: {tensor.sum().item()}')
                print(f'    False count: {(~tensor).sum().item()}')
                print(f'    Sparsity: {(~tensor).sum().item() / tensor.numel() * 100:.2f}%')
                
                # 对mask tensor执行flatten(1)操作
                flattened_mask = tensor.flatten(1)
                print(f'    Flattened shape: {flattened_mask.shape}')
                
                # 创建可视化
                plt.figure(figsize=(10, 8))
                plt.imshow(flattened_mask.numpy(), cmap='binary')
                plt.title(f'Mask Visualization: {key}')
                plt.xlabel('Flattened Dimension')
                plt.ylabel('Batch/Channel Dimension')
                
                # 保存图片
                safe_key = key.replace('.', '_').replace('/', '_')
                safe_folder_name = checkpoint_folder.name.replace('/', '_').replace('\\', '_')
                filename = f'{safe_folder_name}_{checkpoint_file.stem}_{safe_key}_mask.png'
                filepath = figs_dir / filename
                plt.savefig(filepath, dpi=150, bbox_inches='tight')
                plt.close()
                
                print(f'    Saved visualization to: {filepath}')
                print()
                
        except Exception as e:
            print(f'Error reading {checkpoint_file.name}: {e}')
    
    print(f'\nAll visualizations saved to: {figs_dir}')


def main():
    """Main function - using Fire library to provide CLI interface"""
    print('Checkpoint Manager - Unified checkpoint management tool')
    print('Use --help to view available commands and options')
    
    # Check if checkpoints folder exists in STORAGE_DIR
    checkpoints_path = Path(STORAGE_DIR) / 'checkpoints'
    if not checkpoints_path.exists():
        print(f'Warning: checkpoints folder not found in {STORAGE_DIR}')
        print('Please ensure checkpoints folder exists and contains completed training checkpoints')


if __name__ == '__main__':
    fire.Fire({
        'clean': clean,
        'table': table,
        'collect': collect,
        'mask': mask,
        'main': main
    })
