"""Smoke test: run CNN-BiGRU+Aug for 1 seed × 3 epochs to verify the
project end-to-end. Run from project/ as:

    SMOKE_TEST=1 python -m src._smoke_test
"""
from __future__ import annotations

import os
os.environ.setdefault('SMOKE_TEST', '1')
os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')  # suppress info logs

from src.experiment import run_experiment

if __name__ == '__main__':
    m = run_experiment('CNN-BiGRU+Aug', seed=42)
    print('\n=== smoke test result ===')
    for k in ('experiment', 'seed', 'accuracy', 'f1_weighted',
              'f1_macro', 'n_params', 'train_time_s',
              'inference_ms_per_sample'):
        print(f'  {k}: {m.get(k)}')
