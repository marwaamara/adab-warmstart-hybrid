"""ADAB dataset loading, top-K class selection, deterministic train/val/test split.

Splits are computed once with the configured split_seed and persisted to disk
(train_indices.npy, val_indices.npy, test_indices.npy + label_mapping.json).
All experiments reuse the saved indices for fair comparison.
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import DATA_CONFIG, DIRS, splits_dir


def parse_inkml(path: str) -> list[np.ndarray]:
    tree = ET.parse(path)
    root = tree.getroot()
    ns = {'ink': 'http://www.w3.org/2003/InkML'}
    strokes = []
    for trace in root.findall('.//ink:trace', ns):
        text = (trace.text or '').strip()
        points = []
        for pt in text.split(','):
            coords = pt.strip().split()
            if len(coords) >= 2:
                try:
                    x, y = float(coords[0]), float(coords[1])
                    points.append([x, y])
                except ValueError:
                    continue
        if points:
            strokes.append(np.array(points, dtype=np.float32))
    return strokes


def parse_upx_label(path: str) -> str:
    tree = ET.parse(path)
    root = tree.getroot()
    for elem in root.iter():
        if 'alternate' in elem.tag:
            return elem.get('value', '') or ''
    return ''


def load_adab_samples() -> list[dict]:
    """Return [{'strokes': [...], 'label': str}, ...] for all parseable samples."""
    cfg = DATA_CONFIG
    samples: list[dict] = []
    for s in cfg['sets']:
        inkml_dir = Path(cfg['adab_root']) / s / 'inkml'
        upx_dir   = Path(cfg['adab_root']) / s / 'upx'
        if not inkml_dir.is_dir():
            continue
        for fn in sorted(os.listdir(inkml_dir)):
            if not fn.endswith('.inkml'):
                continue
            fid = fn[:-len('.inkml')]
            try:
                strokes = parse_inkml(str(inkml_dir / fn))
                label = parse_upx_label(str(upx_dir / (fid + '.upx'))).strip()
                if strokes and label:
                    samples.append({'strokes': strokes, 'label': label})
            except Exception:
                continue
    return samples


def top_k_filter(samples: list[dict], k: int) -> tuple[list[dict], list[str]]:
    counts = Counter(s['label'] for s in samples)
    top = [l for l, _ in counts.most_common(k)]
    top_set = set(top)
    return [s for s in samples if s['label'] in top_set], sorted(top)


def make_or_load_splits(force: bool = False) -> dict:
    """Return dict with arrays: y_all, X_strokes (object), indices (train/val/test),
    label2idx, idx2label.

    Writes to <data_splits>/ on first call; reloads thereafter.
    """
    sd = splits_dir()
    idx_train_p = sd / 'train_indices.npy'
    idx_val_p   = sd / 'val_indices.npy'
    idx_test_p  = sd / 'test_indices.npy'
    labels_p    = sd / 'labels.npy'
    strokes_p   = sd / 'strokes.pkl'  # raw strokes preserved for aug
    mapping_p   = sd / 'label_mapping.json'

    if not force and all(p.exists() for p in (idx_train_p, idx_val_p,
                                              idx_test_p, labels_p,
                                              strokes_p, mapping_p)):
        import pickle
        with open(strokes_p, 'rb') as f:
            strokes = pickle.load(f)
        y_all = np.load(labels_p)
        with open(mapping_p, 'r', encoding='utf-8') as f:
            mapping = json.load(f)
        idx2label = {int(k): v for k, v in mapping['idx2label'].items()}
        label2idx = mapping['label2idx']
        return {
            'X_strokes': strokes,
            'y_all':     y_all,
            'train_idx': np.load(idx_train_p),
            'val_idx':   np.load(idx_val_p),
            'test_idx':  np.load(idx_test_p),
            'label2idx': label2idx,
            'idx2label': idx2label,
            'num_classes': len(label2idx),
        }

    # Fresh build
    cfg = DATA_CONFIG
    print(f"[data] Loading ADAB from {cfg['adab_root']} ...")
    raw = load_adab_samples()
    print(f"[data] {len(raw)} raw samples; top-{cfg['top_k_classes']} filter...")
    samples, top_labels = top_k_filter(raw, cfg['top_k_classes'])
    label2idx = {l: i for i, l in enumerate(top_labels)}
    idx2label = {i: l for l, i in label2idx.items()}

    strokes = [s['strokes'] for s in samples]
    y_all   = np.array([label2idx[s['label']] for s in samples], dtype=np.int64)
    print(f"[data] {len(samples)} kept; {len(label2idx)} classes.")

    all_idx = np.arange(len(samples))
    trv_idx, te_idx = train_test_split(
        all_idx,
        test_size=cfg['test_size'],
        random_state=cfg['split_seed'],
        stratify=y_all,
    )
    tr_idx, va_idx = train_test_split(
        trv_idx,
        test_size=cfg['val_size'] / (1 - cfg['test_size']),
        random_state=cfg['split_seed'],
        stratify=y_all[trv_idx],
    )

    import pickle
    np.save(idx_train_p, tr_idx)
    np.save(idx_val_p, va_idx)
    np.save(idx_test_p, te_idx)
    np.save(labels_p, y_all)
    with open(strokes_p, 'wb') as f:
        pickle.dump(strokes, f, protocol=4)
    with open(mapping_p, 'w', encoding='utf-8') as f:
        json.dump({'label2idx': label2idx, 'idx2label': idx2label},
                  f, ensure_ascii=False, indent=2)
    print(f"[data] Splits saved to {sd}")
    print(f"[data] Train/Val/Test = {len(tr_idx)}/{len(va_idx)}/{len(te_idx)}")

    return {
        'X_strokes': strokes,
        'y_all':     y_all,
        'train_idx': tr_idx,
        'val_idx':   va_idx,
        'test_idx':  te_idx,
        'label2idx': label2idx,
        'idx2label': idx2label,
        'num_classes': len(label2idx),
    }
