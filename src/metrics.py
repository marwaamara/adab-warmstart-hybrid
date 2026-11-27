"""Metrics computation + persistence.

Includes CER (Character Error Rate) and WER (Word Error Rate) computed in
the style of Molavi & BabaAli (NCA 2024), adapted to closed-vocabulary
single-word classification: predicted class index → Arabic word string,
then Levenshtein distance against the true word string.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix,
)


def levenshtein(a: str, b: str) -> int:
    """Standard char-level edit distance (insertions/deletions/substitutions)."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(
                prev[j + 1] + 1,        # deletion
                cur[j] + 1,             # insertion
                prev[j] + (ca != cb),   # substitution
            ))
        prev = cur
    return prev[-1]


def compute_cer_wer(true_idx: np.ndarray, pred_idx: np.ndarray,
                    idx2label: dict) -> dict:
    """CER = Σ levenshtein / Σ |true_str|.
    WER = mismatched samples / total samples  (= 1 − accuracy in our 1-word
    setting, but reported explicitly to align with the reference paper).
    """
    total_chars, total_edits, wrong = 0, 0, 0
    for ti, pi in zip(true_idx, pred_idx):
        t = idx2label[int(ti)]
        p = idx2label[int(pi)]
        total_chars += len(t)
        total_edits += levenshtein(t, p)
        if t != p:
            wrong += 1
    n = len(true_idx)
    return {
        'cer': float(total_edits / total_chars) if total_chars else 0.0,
        'wer': float(wrong / n) if n else 0.0,
        'total_chars': int(total_chars),
        'total_edits': int(total_edits),
    }


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                    y_proba: np.ndarray | None = None) -> dict:
    out = {
        'accuracy':       float(accuracy_score(y_true, y_pred)),
        'precision_weighted': float(precision_score(y_true, y_pred, average='weighted', zero_division=0)),
        'recall_weighted':    float(recall_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_weighted':    float(f1_score(y_true, y_pred, average='weighted', zero_division=0)),
        'f1_macro':       float(f1_score(y_true, y_pred, average='macro', zero_division=0)),
        'precision_macro': float(precision_score(y_true, y_pred, average='macro', zero_division=0)),
        'recall_macro':   float(recall_score(y_true, y_pred, average='macro', zero_division=0)),
    }
    if y_proba is not None and y_proba.shape[1] > 1:
        try:
            from sklearn.metrics import roc_auc_score
            out['roc_auc_ovr_weighted'] = float(
                roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
            )
        except Exception:
            out['roc_auc_ovr_weighted'] = None
    return out


def per_class_report(y_true, y_pred, idx2label):
    classes = sorted(idx2label.keys())
    target_names = [idx2label[i] for i in classes]
    rep = classification_report(y_true, y_pred, labels=classes,
                                target_names=target_names,
                                zero_division=0, output_dict=True)
    rows = []
    for lab in target_names:
        if lab in rep:
            r = rep[lab]
            rows.append({'class': lab, 'precision': r['precision'],
                         'recall': r['recall'], 'f1': r['f1-score'],
                         'support': r['support']})
    return pd.DataFrame(rows)


def save_metrics(metrics: dict, path: str | Path):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)


def save_predictions_csv(y_true, y_pred, y_proba, idx2label, path):
    df = pd.DataFrame({
        'index':      np.arange(len(y_true)),
        'true_idx':   y_true,
        'pred_idx':   y_pred,
        'true_label': [idx2label[int(i)] for i in y_true],
        'pred_label': [idx2label[int(i)] for i in y_pred],
        'confidence': y_proba.max(axis=1) if y_proba is not None else np.nan,
        'correct':    (y_true == y_pred).astype(int),
    })
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, index=False, encoding='utf-8')
    return df


def confusion_matrices(y_true, y_pred, num_classes):
    raw = confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
    norm = raw.astype(float) / np.clip(raw.sum(axis=1, keepdims=True), 1, None)
    return raw, norm
