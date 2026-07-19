import multiprocessing as mp
from multiprocessing import Pool
import numpy as np
import torch
import torch.distributed as dist
import os
import json
import traceback
from datetime import datetime, timedelta
from pathlib import Path
from dataclasses import fields

from trainer import train_single_model
# from trainer_star import train_single_model
from arg_parser import parse_args, Args
# from config import STORAGE_DIR
from config import CKPT_DIR


def create_checkpoint_dir(args: Args) -> str:
    """
    Create checkpoint directory with timestamp and experiment info
    
    Args:
        args: Training arguments
        
    Returns:
        str: Path to created checkpoint directory
    """
    # Generate timestamp
    timestamp = datetime.now().strftime('%m%d%H%M')
    
    # Build folder name
    # folder_name = f'{timestamp}_{args.model_type}_{args.dataset}'
    folder_name = f'{timestamp}'
    if args.tag:
        folder_name += f'_{args.tag}'
    
    # Create folder path
    # checkpoint_dir = Path(STORAGE_DIR) / 'checkpoints' / folder_name
    checkpoint_dir = Path(CKPT_DIR) / 'checkpoints' / folder_name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    
    return checkpoint_dir


def generate_summary_files(args: Args, results: list, summary_stats: dict, checkpoint_dir: str):
    """
    Generate summary.txt and summary.json files with experiment results
    
    Args:
        args: Training arguments
        results: List of training results from each process
        summary_stats: Dictionary containing summary statistics
        checkpoint_dir: Path to checkpoint directory
    """
    summary_txt_file = Path(checkpoint_dir) / 'summary.txt'
    summary_json_file = Path(checkpoint_dir) / 'summary.json'
    
    # Generate summary.txt
    with open(summary_txt_file, 'w', encoding='utf-8') as f:
        # Write experiment header
        f.write('=' * 80 + '\n')
        f.write('CHT-CNN Training Experiment Summary\n')
        f.write('=' * 80 + '\n\n')
        
        # Write experiment parameters
        f.write('Experiment Parameters:\n')
        f.write('-' * 40 + '\n')
        
        # Write all Args fields
        for field in fields(Args):
            field_name = field.name
            field_value = getattr(args, field_name, None)
            if field_value is not None:
                f.write(f'{field_name}: {field_value}\n')        
        f.write('\n')
        
        # Write individual process results
        f.write('Individual Process Results:\n')
        f.write('-' * 40 + '\n')
        f.write('Accuracy-based Results:\n')
        for result in results:
            process_id = result['process_id']
            acc_based = result['acc_based']
            f.write(f'Process {process_id}: Test accuracy {acc_based["test_accuracy"]:.2f}%, Best validation accuracy {acc_based["best_val_accuracy"]:.2f}%, Best epoch {acc_based["best_epoch"]}\n')
        
        f.write('Loss-based Results:\n')
        for result in results:
            process_id = result['process_id']
            loss_based = result['loss_based']
            f.write(f'Process {process_id}: Test accuracy {loss_based["test_accuracy"]:.2f}%, Best validation accuracy {loss_based["best_val_accuracy"]:.2f}%, Best epoch {loss_based["best_epoch"]}\n')
        
        f.write('Training and Validation History:\n')
        for result in results:
            process_id = result['process_id']
            acc_based = result['acc_based']
            f.write(f'Process {process_id}:\n')
            f.write(f'  Training Loss History: {acc_based["train_loss_history"]}\n')
            f.write(f'  Training Accuracy History: {acc_based["train_acc_history"]}\n')
            f.write(f'  Validation Loss History: {acc_based["val_loss_history"]}\n')
            f.write(f'  Validation Accuracy History: {acc_based["val_acc_history"]}\n')
            f.write(f'  Test Accuracy History: {acc_based["test_acc_history"]}\n')
        
        # Write summary statistics
        f.write('Statistical Summary:\n')
        f.write('-' * 40 + '\n')

        f.write(f'Average best validation accuracy: {summary_stats["acc_based"]["avg_best_val_acc"]:.2f}%\n')
        
        f.write('Accuracy-based Summary:\n')
        f.write(f'Average test accuracy: {summary_stats["acc_based"]["avg_test_acc"]:.2f}%\n')
        f.write(f'Test accuracy standard error: {summary_stats["acc_based"]["avg_test_acc_se"]:.2f}%\n')
        f.write(f'Average best epoch: {summary_stats["acc_based"]["avg_best_epoch"]:.1f}\n')
        # f.write(f'Best epoch standard error: {summary_stats["acc_based"]["avg_best_epoch_se"]:.1f}\n\n')
        
        f.write('Loss-based Summary:\n')
        f.write(f'Average test accuracy: {summary_stats["loss_based"]["avg_test_acc"]:.2f}%\n')
        f.write(f'Test accuracy standard error: {summary_stats["loss_based"]["avg_test_acc_se"]:.2f}%\n')
        f.write(f'Average best epoch: {summary_stats["loss_based"]["avg_best_epoch"]:.1f}\n')
        # f.write(f'Best epoch standard error: {summary_stats["loss_based"]["avg_best_epoch_se"]:.1f}\n\n')
        
        # Write experiment timestamp
        f.write('Experiment completed at: ' + datetime.now().strftime('%Y-%m-%d %H:%M:%S') + '\n')
        f.write('=' * 80 + '\n')
        f.write(f'Tag: {args.tag}\n')
    
    # Generate summary.json
    summary_data = {
        'args': {field.name: getattr(args, field.name, None) for field in fields(Args)},
        
        # Results
        'acc_based': {
            'average_test_acc': summary_stats['acc_based']['avg_test_acc'],
            'test_acc_standard_error': summary_stats['acc_based']['avg_test_acc_se'],
            'average_best_epoch': summary_stats['acc_based']['avg_best_epoch']
        },
        'loss_based': {
            'average_test_acc': summary_stats['loss_based']['avg_test_acc'],
            'test_acc_standard_error': summary_stats['loss_based']['avg_test_acc_se'],
            'average_best_epoch': summary_stats['loss_based']['avg_best_epoch']
        },
        'average_best_validation_acc': summary_stats['acc_based']['avg_best_val_acc'],
        
        # Training histories for all processes
        'training_histories': {
            'train_loss_history': [result['acc_based']['train_loss_history'] for result in results],
            'train_acc_history': [result['acc_based']['train_acc_history'] for result in results],
            'val_loss_history': [result['acc_based']['val_loss_history'] for result in results],
            'val_acc_history': [result['acc_based']['val_acc_history'] for result in results],
            'test_acc_history': [result['acc_based']['test_acc_history'] for result in results]
        },
        
        # Timestamp
        'experiment_completed_at': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    }
    
    with open(summary_json_file, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    print(f'[INFO] Summary files generated: {summary_txt_file} and {summary_json_file}')


def write_error_to_result_dir(checkpoint_dir: str, process_id: int, error: Exception):
    error_file = Path(checkpoint_dir) / f'process{process_id}-error.txt'
    timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
    with open(error_file, 'w', encoding='utf-8') as f:
        f.write(f'Timestamp: {timestamp}\n')
        f.write(f'Process ID: {process_id}\n')
        f.write(f'Error Type: {type(error).__name__}\n')
        f.write(f'Error Message: {str(error)}\n\n')
        f.write('Traceback:\n')
        f.write(traceback.format_exc())
    print(f'[INFO] Error details saved to: {error_file}')


def run_single_process_experiment(args: Args):
    """
    Run single process experiment (num_processes=1)
    
    Args:
        args: Training arguments
        
    Returns:
        dict: Training results
    """
    print(f'[INFO] Starting single process training...')
    print(f'[INFO] Using dataset: {args.dataset}')
    print(f'[INFO] Using model: {args.model_type}')
    print('-' * 60)
    
    # Create checkpoint directory
    checkpoint_dir = create_checkpoint_dir(args)
    
    # Train single model
    try:
        result_dict = train_single_model(args, process_id=0, checkpoint_path=checkpoint_dir)
        acc_based = result_dict['acc_based']
        loss_based = result_dict['loss_based']
        
        print('\n' + '=' * 60)
        print('Training Results:')
        print('=' * 60)
        print('Accuracy-based Results:')
        print(f'Test accuracy: {acc_based["test_accuracy"]:.2f}%')
        print(f'Best validation accuracy: {acc_based["best_val_accuracy"]:.2f}%')
        print('\nLoss-based Results:')
        print(f'Test accuracy: {loss_based["test_accuracy"]:.2f}%')
        print(f'Best validation accuracy: {loss_based["best_val_accuracy"]:.2f}%')
        print('=' * 60)
        
        # Create result structure compatible with multi-process format
        results = [{
            'process_id': 0,
            'acc_based': acc_based,
            'loss_based': loss_based
        }]
        
        # Calculate summary statistics (same as multi-process for consistency)
        summary_stats = {
            'acc_based': {
                'avg_test_acc': acc_based['test_accuracy'],
                'avg_test_acc_se': 0.0,  # No standard error for single process
                'avg_best_val_acc': acc_based['best_val_accuracy'],
                'avg_best_epoch': acc_based['best_epoch'],
                'avg_best_epoch_se': 0.0,
            },
            'loss_based': {
                'avg_test_acc': loss_based['test_accuracy'],
                'avg_test_acc_se': 0.0,  # No standard error for single process
                'avg_best_val_acc': loss_based['best_val_accuracy'],
                'avg_best_epoch': loss_based['best_epoch'],
                'avg_best_epoch_se': 0.0,
            }
        }
        
        # Generate summary files
        generate_summary_files(args, results, summary_stats, checkpoint_dir)
        
        # Rename checkpoint folder with test accuracy information
        try:
            old_dir = Path(checkpoint_dir)
            new_dir = old_dir.parent / f"{old_dir.name}_({acc_based['test_accuracy']:.2f})"
            old_dir.rename(new_dir)
            print(f'[INFO] Checkpoint folder renamed to: {new_dir}')
        except Exception as e:
            print(f'[WARNING] Failed to rename checkpoint folder: {e}')
        
        return {
            'results': results,
            'acc_based': summary_stats['acc_based'],
            'loss_based': summary_stats['loss_based']
        }
        
    except Exception as e:
        print(f'[ERROR] Training failed: {str(e)}')
        write_error_to_result_dir(checkpoint_dir, process_id=0, error=e)
        raise


def run_multiprocess_experiment(args: Args):
    """
    Run multi-process experiment (num_processes > 1)
    
    Args:
        args: Training arguments
        
    Returns:
        dict: Training results
    """
    print(f'[INFO] Starting multi-process parallel training with {args.num_processes} models...')
    print(f'[INFO] Using dataset: {args.dataset}')
    print(f'[INFO] Using model: {args.model_type}')
    print('-' * 60)
    
    checkpoint_dir = create_checkpoint_dir(args)
    
    results = []
    with Pool(processes=args.num_processes) as pool:
        async_results = [pool.apply_async(train_single_model, args=(args, process_id, checkpoint_dir)) 
                        for process_id in range(args.num_processes)]
        
        for i, async_result in enumerate(async_results):
            try:
                result_dict = async_result.get()
                acc_based = result_dict['acc_based']
                loss_based = result_dict['loss_based']
                
                results.append({
                    'process_id': i,
                    'acc_based': acc_based,
                    'loss_based': loss_based
                })
                print(f'[Process {i}] Training completed:')
                print(f'  Acc-based - Test accuracy: {acc_based["test_accuracy"]:.2f}%, Best validation accuracy: {acc_based["best_val_accuracy"]:.2f}%, Best epoch: {acc_based["best_epoch"]}')
                print(f'  Loss-based - Test accuracy: {loss_based["test_accuracy"]:.2f}%, Best validation accuracy: {loss_based["best_val_accuracy"]:.2f}%, Best epoch: {loss_based["best_epoch"]}')
            except Exception as e:
                print(f'[Process {i}] Training failed: {str(e)}')
                write_error_to_result_dir(checkpoint_dir, process_id=i, error=e)
                print(f'Terminating all processes due to failure in process {i}')
                pool.terminate()
                pool.join()
                raise e
    
    if results:
        # Extract acc-based results
        acc_results = [result['acc_based'] for result in results]
        acc_test_accuracies = [result['test_accuracy'] for result in acc_results]
        acc_best_val_accuracies = [result['best_val_accuracy'] for result in acc_results]
        acc_best_epochs = [result['best_epoch'] for result in acc_results]
        
        # Extract loss-based results
        loss_results = [result['loss_based'] for result in results]
        loss_test_accuracies = [result['test_accuracy'] for result in loss_results]
        loss_best_val_accuracies = [result['best_val_accuracy'] for result in loss_results]
        loss_best_epochs = [result['best_epoch'] for result in loss_results]
        
        # Calculate acc-based averages
        avg_acc_test_acc = sum(acc_test_accuracies) / len(acc_test_accuracies)
        avg_acc_best_val_acc = sum(acc_best_val_accuracies) / len(acc_best_val_accuracies)
        avg_acc_best_epoch = sum(acc_best_epochs) / len(acc_best_epochs)
        
        # Calculate loss-based averages
        avg_loss_test_acc = sum(loss_test_accuracies) / len(loss_test_accuracies)
        avg_loss_best_val_acc = sum(loss_best_val_accuracies) / len(loss_best_val_accuracies)
        avg_loss_best_epoch = sum(loss_best_epochs) / len(loss_best_epochs)
        
        # Calculate standard errors
        avg_acc_test_acc_se = np.std(acc_test_accuracies) / np.sqrt(len(acc_test_accuracies))
        avg_acc_best_epoch_se = np.std(acc_best_epochs) / np.sqrt(len(acc_best_epochs))
        avg_loss_test_acc_se = np.std(loss_test_accuracies) / np.sqrt(len(loss_test_accuracies))
        avg_loss_best_epoch_se = np.std(loss_best_epochs) / np.sqrt(len(loss_best_epochs))
        
        print('\n' + '=' * 60)
        print('Training Results Summary:')
        print('=' * 60)
        print('Accuracy-based Results:')
        for result in results:
            process_id = result['process_id']
            acc_based = result['acc_based']
            print(f'Process {process_id}: Test accuracy {acc_based["test_accuracy"]:.2f}%, Best validation accuracy {acc_based["best_val_accuracy"]:.2f}%, Best epoch {acc_based["best_epoch"]}')
        
        print('\nLoss-based Results:')
        for result in results:
            process_id = result['process_id']
            loss_based = result['loss_based']
            print(f'Process {process_id}: Test accuracy {loss_based["test_accuracy"]:.2f}%, Best validation accuracy {loss_based["best_val_accuracy"]:.2f}%, Best epoch {loss_based["best_epoch"]}')
        
        print(f'\nAccuracy-based Summary:')
        print(f'Average test accuracy: {avg_acc_test_acc:.2f}%')
        print(f'Test accuracy standard error: {avg_acc_test_acc_se:.2f}%')
        print(f'Average best validation accuracy: {avg_acc_best_val_acc:.2f}%')
        print(f'Average best epoch: {avg_acc_best_epoch:.1f}')
        # print(f'Best epoch standard error: {avg_acc_best_epoch_se:.1f}')
        
        print(f'\nLoss-based Summary:')
        print(f'Average test accuracy: {avg_loss_test_acc:.2f}%')
        print(f'Test accuracy standard error: {avg_loss_test_acc_se:.2f}%')
        print(f'Average best validation accuracy: {avg_loss_best_val_acc:.2f}%')
        print(f'Average best epoch: {avg_loss_best_epoch:.1f}')
        # print(f'Best epoch standard error: {avg_loss_best_epoch_se:.1f}')
        print('=' * 60)
        
        # Create summary statistics dictionary
        summary_stats = {
            'acc_based': {
                'avg_test_acc': avg_acc_test_acc,
                'avg_test_acc_se': avg_acc_test_acc_se,
                'avg_best_val_acc': avg_acc_best_val_acc,
                'avg_best_epoch': avg_acc_best_epoch,
                'avg_best_epoch_se': avg_acc_best_epoch_se,
            },
            'loss_based': {
                'avg_test_acc': avg_loss_test_acc,
                'avg_test_acc_se': avg_loss_test_acc_se,
                'avg_best_val_acc': avg_loss_best_val_acc,
                'avg_best_epoch': avg_loss_best_epoch,
                'avg_best_epoch_se': avg_loss_best_epoch_se,
            }
        }
        
        # Generate summary.txt file
        generate_summary_files(args, results, summary_stats, checkpoint_dir)
        
        # Rename checkpoint folder with test accuracy information
        try:
            old_dir = Path(checkpoint_dir)
            new_dir = old_dir.parent / f"{old_dir.name}_({avg_acc_test_acc:.2f})"
            old_dir.rename(new_dir)
            print(f'[INFO] Checkpoint folder renamed to: {new_dir}')
        except Exception as e:
            print(f'[WARNING] Failed to rename checkpoint folder: {e}')
        
        return {
            'results': results,
            'acc_based': summary_stats['acc_based'],
            'loss_based': summary_stats['loss_based']
        }
    else:
        print('[ERROR] No successful training results')
        return None


def run_experiment(args: Args):
    """
    Main experiment runner that chooses between single and multi-process training
    
    Args:
        args: Training arguments
        
    Returns:
        dict: Training results
    """
    if args.num_processes == 1:
        return run_single_process_experiment(args)
    else:
        return run_multiprocess_experiment(args)


def main():
    # Parse command line arguments
    args = parse_args()
    if args.distributed:
        local_rank = int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(local_rank)
        # timeout 调大到 60min：训练途中若某个 rank 因共用卡争抢 / 数据 I/O 卡顿而
        # 短暂掉队，默认 10min 看门狗会把整组打死（本次 epoch1 中途的单标量 ALLREDUCE
        # 超时即属此类）。device_id 让 barrier 绑定到本 rank 的设备，消除告警并更稳。
        dist.init_process_group(
            backend='nccl',
            timeout=timedelta(minutes=60),
            device_id=torch.device(f'cuda:{local_rank}'),
        )
        # 广播 checkpoint 目录给所有 rank：续训时每个 rank 都要能读到 resume.pth，
        # 从而恢复出完全一致的权重 / 优化器 / 掩码状态。
        if local_rank == 0:
            if args.checkpoint and os.path.isdir(args.checkpoint) \
                    and os.path.exists(os.path.join(args.checkpoint, 'resume.pth')):
                cdir = args.checkpoint
                print(f'[INFO] Resuming into existing checkpoint dir: {cdir}')
            else:
                cdir = create_checkpoint_dir(args)
            checkpoint_list = [cdir]
        else:
            checkpoint_list = [None]
        dist.broadcast_object_list(checkpoint_list, src=0)
        checkpoint_dir = checkpoint_list[0]
        result_dict = train_single_model(args, process_id=local_rank, checkpoint_path=checkpoint_dir)
        if local_rank == 0:
            results = [{
                'process_id': 0,
                'acc_based': result_dict['acc_based'],
                'loss_based': result_dict['loss_based']
            }]
            summary_stats = {
                'acc_based': {
                    'avg_test_acc': result_dict['acc_based']['test_accuracy'],
                    'avg_test_acc_se': 0.0,
                    'avg_best_val_acc': result_dict['acc_based']['best_val_accuracy'],
                    'avg_best_epoch': result_dict['acc_based']['best_epoch'],
                    'avg_best_epoch_se': 0.0,
                },
                'loss_based': {
                    'avg_test_acc': result_dict['loss_based']['test_accuracy'],
                    'avg_test_acc_se': 0.0,
                    'avg_best_val_acc': result_dict['loss_based']['best_val_accuracy'],
                    'avg_best_epoch': result_dict['loss_based']['best_epoch'],
                    'avg_best_epoch_se': 0.0,
                }
            }
            generate_summary_files(args, results, summary_stats, checkpoint_dir)
            old_dir = Path(checkpoint_dir)
            new_dir = old_dir.parent / f"{old_dir.name}_({result_dict['acc_based']['test_accuracy']:.2f})"
            try:
                old_dir.rename(new_dir)
            except Exception:
                pass
        dist.destroy_process_group()
        return
    
    # Set multiprocessing start method only for multi-process experiments
    if args.num_processes > 1:
        mp.set_start_method('spawn', force=True)

    result = run_experiment(args)
    
    if result:
        print(f'\n[INFO] Run parameters:')
        print(f'  Sparsity: {args.sparsity}')
        print(f'  Link update ratio: {args.link_update_ratio}')
        print(f'  Remove method: {args.remove_method}')
        print(f'  Regrow method: {args.regrow_method}')
        print(f'  CH method: {args.ch_method}')
        print(f'  MLP sparsity: {args.mlp_sparsity}')
        print(f'  Soft: {args.soft}')

        print('')
        print(f'  Dataset: {args.dataset}')
        print(f'  Model type: {args.model_type}')
        print('-' * 60)
        print(f'[INFO] Experiment completed!')
        # print(f'Average best validation accuracy: {result["loss_based"]["avg_best_val_acc"]:.2f}%')
        print('Accuracy-based results:')
        print(f'  Average test accuracy: {result["acc_based"]["avg_test_acc"]:.2f}%')
        print(f'  Test accuracy standard error: {result["acc_based"]["avg_test_acc_se"]:.2f}%')
        print('Loss-based results:')
        print(f'  Average test accuracy: {result["loss_based"]["avg_test_acc"]:.2f}%')
        print(f'  Test accuracy standard error: {result["loss_based"]["avg_test_acc_se"]:.2f}%')


if __name__ == '__main__':
    main()
