"""Central configuration: paths, hyperparameters, seeds.

All paths are absolute, anchored at the project root that contains this file's
parent directory. This makes notebooks runnable from any working directory.
"""
from __future__ import annotations

import os
from pathlib import Path

# Project root = parent of src/
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ADAB_ROOT = PROJECT_ROOT.parent / 'ADAB_extracted'

# ---- Directories ----
DIRS = {
    'notebooks':          PROJECT_ROOT / 'notebooks',
    'src':                PROJECT_ROOT / 'src',
    'models':             PROJECT_ROOT / 'models',
    'logs':               PROJECT_ROOT / 'logs',
    'metrics':            PROJECT_ROOT / 'metrics',
    'predictions':        PROJECT_ROOT / 'predictions',
    'plots':              PROJECT_ROOT / 'plots',
    'confusion_matrices': PROJECT_ROOT / 'confusion_matrices',
    'embeddings':         PROJECT_ROOT / 'embeddings',
    'histories':          PROJECT_ROOT / 'histories',
    'reports':            PROJECT_ROOT / 'reports',
    'checkpoints':        PROJECT_ROOT / 'checkpoints',
    'tables':             PROJECT_ROOT / 'tables',
    'configs':            PROJECT_ROOT / 'configs',
    'results_summary':    PROJECT_ROOT / 'results_summary',
    'data_splits':        PROJECT_ROOT / 'data_splits',
}

for _d in DIRS.values():
    _d.mkdir(parents=True, exist_ok=True)

# ---- Dataset / split config ----
# top_k_classes is overridable via env var TOP_K (e.g. TOP_K=100). All artifact
# paths embed the variant ("top50", "top100") so multiple variants coexist on
# disk without collision.
_TOP_K = int(os.environ.get('TOP_K', 50))

DATA_CONFIG = {
    'adab_root':       str(ADAB_ROOT),
    'sets':            ['set_1', 'set_2', 'set_3'],
    'top_k_classes':   _TOP_K,
    'max_seq_len':     200,
    'feature_dim':     8,
    'test_size':       0.20,
    'val_size':        0.10,  # of the remaining train+val pool
    'split_seed':      42,    # single seed for the data split (shared across all experiments)
}


def get_variant() -> str:
    """Short label embedded in all artifact filenames (e.g. 'top50')."""
    return f"top{DATA_CONFIG['top_k_classes']}"

# ---- Training hyperparameters ----
TRAIN_CONFIG = {
    'batch_size':      32,
    'epochs':          30,
    'patience':        8,
    'learning_rate':   1e-3,
    'weight_decay':    1e-4,
    'lr_schedule':     'cosine',   # 'cosine' | 'constant'
    'clipnorm':        5.0,
}

# ---- Augmentation config ----
AUG_CONFIG = {
    'n_augmentations_per_sample': 2,   # → ~3x training set (orig + 2)
    'scale_range':     (0.85, 1.15),
    'rotate_range':    (-8, 8),
    'jitter_std':      0.4,
    'drop_prob':       0.05,
    'speed_factor':    (0.85, 1.15),
}

# ---- Seeds for multi-seed runs ----
SEEDS = [42, 123, 2025]

# ---- Smoke-test override (set via env or notebook flag) ----
SMOKE_TEST = os.environ.get('SMOKE_TEST', '0') == '1'
if SMOKE_TEST:
    TRAIN_CONFIG['epochs'] = 3
    TRAIN_CONFIG['patience'] = 2

# Env override for epochs / patience (useful for KHATT runs that are slower).
if 'EPOCHS' in os.environ:
    TRAIN_CONFIG['epochs'] = int(os.environ['EPOCHS'])
if 'PATIENCE' in os.environ:
    TRAIN_CONFIG['patience'] = int(os.environ['PATIENCE'])

# ---- Misc ----
EXPERIMENT_NAMES = [
    'CNN-BiGRU+Aug',
    'CNN-BiLSTM+Aug',
    'Hybrid-GRU-Scratch+Aug',
    'Hybrid-GRU-Warmstart+Aug',
    'Hybrid-LSTM-Warmstart+Aug',
]


def artifact_path(kind: str, exp: str, seed: int, suffix: str) -> str:
    """e.g. artifact_path('models', 'CNN-BiGRU+Aug', 42, '.keras')
    →  '<...>/models/CNN-BiGRU_Aug__top50__seed42.keras'
    """
    safe = exp.replace('+', '_').replace('/', '_')
    variant = get_variant()
    name = f"{safe}__{variant}__seed{seed}{suffix}"
    return str(DIRS[kind] / name)


def splits_dir() -> Path:
    """Per-variant subdir of data_splits/, e.g. data_splits/top50/."""
    p = DIRS['data_splits'] / get_variant()
    p.mkdir(parents=True, exist_ok=True)
    return p
