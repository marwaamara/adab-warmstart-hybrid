"""Online-KHATT experiment orchestrator (CTC).

Mirrors `experiment.py` for the CTC setting:
  - shared train/val/test split + cached features (build once)
  - per-seed train loop with restart-safe checkpoints
  - test-set CER & WER (paper-aligned)
  - optional warm-start from a previously trained CNN-BiRNN-CTC seed
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import DIRS, SEEDS, TRAIN_CONFIG, artifact_path, get_variant, DATA_CONFIG
from .reproducibility import set_global_seed, capture_env
from .khatt_data import make_or_load_khatt_splits
from .models_ctc import build_ctc_model
from .models import transfer_weights
from .training_ctc import fit_ctc
from .decoding import greedy_decode, cer_wer_corpus


def _strings_from_padded(y_padded, y_lens, vocab_inv):
    out: list[str] = []
    for row, L in zip(y_padded, y_lens):
        out.append(''.join(vocab_inv.get(int(c), '') for c in row[:L] if int(c) != 0))
    return out


def _decode_to_strings(logits, input_lens, vocab_inv):
    seqs = greedy_decode(logits, input_lens)
    return [''.join(vocab_inv.get(int(c), '') for c in s) for s in seqs]


def _save_env_once():
    p = DIRS['configs'] / 'environment.json'
    if not p.exists():
        capture_env(str(p))


def run_khatt_experiment(experiment: str, seed: int,
                         warmstart_from: str | None = None) -> dict:
    """Single (experiment, seed) run on Online-KHATT, returns metrics dict."""
    # Force the variant tag for KHATT artifacts.
    DATA_CONFIG['top_k_classes'] = 0  # not meaningful here
    _save_env_once()
    set_global_seed(seed)

    data = make_or_load_khatt_splits()
    V = len(data['vocab'])
    T_in = data['X_train'].shape[1]

    model = build_ctc_model(experiment, T_in, V)
    n_params = int(model.count_params())

    transferred: list[str] = []
    if warmstart_from is not None:
        src_path = Path(artifact_path('checkpoints', warmstart_from, seed, '_best.keras'))
        if not src_path.exists():
            raise FileNotFoundError(f'warm-start source missing: {src_path}')
        src = tf.keras.models.load_model(src_path, compile=False)
        transferred = transfer_weights(src, model)
        print(f'   [warmstart] transferred {len(transferred)} layers: {transferred}')

    fit_out = fit_ctc(model, data, experiment, seed)
    model = fit_out['model']

    # Test-set evaluation
    logits = model.predict(data['X_test'], batch_size=TRAIN_CONFIG['batch_size'], verbose=0)
    lx_te = np.minimum(data['lenX_test'] // 4, logits.shape[1])
    pred_strs = _decode_to_strings(logits, lx_te, data['vocab_inv'])
    true_strs = _strings_from_padded(data['Y_test'], data['lenY_test'], data['vocab_inv'])
    cw = cer_wer_corpus(pred_strs, true_strs)

    metrics = {
        'experiment': experiment, 'seed': seed,
        'dataset': 'Online-KHATT',
        'variant': 'khatt',
        'cer': cw['cer'], 'wer': cw['wer'],
        'total_chars': cw['total_chars'], 'total_words': cw['total_words'],
        'n_params': n_params,
        'train_time_s': fit_out['train_time_s'],
        'epochs_run': fit_out['history'].get('stopped_epoch'),
        'warmstart_from': warmstart_from,
        'warmstart_transferred_layers': transferred,
    }
    # Persist artifacts.
    safe = experiment.replace('+', '_').replace('/', '_')
    metrics_p = DIRS['metrics'] / f'{safe}__khatt__seed{seed}.json'
    metrics_p.parent.mkdir(parents=True, exist_ok=True)
    with open(metrics_p, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    # Save a sample of predictions for inspection
    preds_p = DIRS['predictions'] / f'{safe}__khatt__seed{seed}.txt'
    with open(preds_p, 'w', encoding='utf-8') as f:
        for p, t in list(zip(pred_strs, true_strs))[:200]:
            f.write(f'TRUE: {t}\nPRED: {p}\n---\n')

    # Final model
    final_p = DIRS['models'] / f'{safe}__khatt__seed{seed}_final.keras'
    model.save(final_p)
    print(f'   TEST CER={cw["cer"]:.4f}  WER={cw["wer"]:.4f}')
    return metrics


def run_khatt_multi_seed(experiment: str, seeds=SEEDS,
                         warmstart_from: str | None = None) -> list[dict]:
    # Allow overriding seed list via KHATT_SEEDS env var (comma-separated).
    seeds_env = os.environ.get('KHATT_SEEDS')
    if seeds_env:
        seeds = tuple(int(s) for s in seeds_env.split(',') if s.strip())
    out = []
    for s in seeds:
        print(f'\n=== KHATT | {experiment} | seed {s} ===')
        out.append(run_khatt_experiment(experiment, s, warmstart_from=warmstart_from))
    return out
