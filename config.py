import os

STORAGE_DIR = os.environ.get('DISK_BASE', None)
CKPT_DIR = os.environ.get('CKPT_DIR', '.')
if STORAGE_DIR is None:
    raise RuntimeError('DISK_BASE environment variable is not set')
