"""Recompute CER/WER for any existing predictions CSVs and merge into metrics
JSONs. No retraining, no model loading — works off the saved (true_label,
pred_label) string columns.

    python -m src._reeval_cer_wer
    TOP_K=100 python -m src._reeval_cer_wer
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .config import DIRS, get_variant
from .metrics import levenshtein


def reeval_one(pred_csv: Path) -> dict:
    df = pd.read_csv(pred_csv)
    total_chars, total_edits, wrong = 0, 0, 0
    for t, p in zip(df['true_label'].astype(str), df['pred_label'].astype(str)):
        total_chars += len(t)
        total_edits += levenshtein(t, p)
        if t != p:
            wrong += 1
    n = len(df)
    return {
        'cer': float(total_edits / total_chars) if total_chars else 0.0,
        'wer': float(wrong / n) if n else 0.0,
        'total_chars': int(total_chars),
        'total_edits': int(total_edits),
    }


def main():
    var = get_variant()
    n_updated = 0
    for pcsv in sorted(DIRS['predictions'].glob(f'*__{var}__seed*.csv')):
        # the matching metrics file
        metrics_p = DIRS['metrics'] / (pcsv.stem + '.json')
        if not metrics_p.exists():
            print(f'  skip (no metrics): {pcsv.name}')
            continue
        ce = reeval_one(pcsv)
        with open(metrics_p, 'r', encoding='utf-8') as f:
            m = json.load(f)
        m.update(ce)
        if 'variant' not in m:
            m['variant'] = var
        with open(metrics_p, 'w', encoding='utf-8') as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        print(f'  {pcsv.stem}: CER={ce["cer"]:.4f}  WER={ce["wer"]:.4f}')
        n_updated += 1
    print(f'\nUpdated {n_updated} metrics files (variant={var}).')


if __name__ == '__main__':
    main()
