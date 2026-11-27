"""Per-sample feature extraction: [x, y, dx, dy, pen_up, speed, angle, curvature]."""
from __future__ import annotations

import numpy as np

from .config import DATA_CONFIG


def strokes_to_sequence(strokes: list[np.ndarray]) -> np.ndarray:
    """[(x, y, pen_up)] sequence — pen_up is set at the last point of every stroke
    except the last stroke (matches the PyTorch pipeline behavior)."""
    pts = []
    n_strokes = len(strokes)
    for i, st in enumerate(strokes):
        for j, p in enumerate(st):
            pen_up = 1.0 if (j == len(st) - 1 and i < n_strokes - 1) else 0.0
            pts.append([p[0], p[1], pen_up])
    return np.array(pts, dtype=np.float32) if pts else np.zeros((0, 3), np.float32)


def compute_features(seq_xy: np.ndarray) -> np.ndarray:
    """8-dim per-point features."""
    n = len(seq_xy)
    f = np.zeros((n, 8), dtype=np.float32)
    if n == 0:
        return f
    f[:, 0] = seq_xy[:, 0]
    f[:, 1] = seq_xy[:, 1]
    f[:, 4] = seq_xy[:, 2]
    dx = np.zeros(n, np.float32)
    dy = np.zeros(n, np.float32)
    dx[1:] = seq_xy[1:, 0] - seq_xy[:-1, 0]
    dy[1:] = seq_xy[1:, 1] - seq_xy[:-1, 1]
    f[:, 2] = dx
    f[:, 3] = dy
    speed = np.sqrt(dx ** 2 + dy ** 2)
    f[:, 5] = speed
    angle = np.arctan2(dy, dx + 1e-8)
    f[:, 6] = angle
    curv = np.zeros(n, np.float32)
    curv[1:] = angle[1:] - angle[:-1]
    f[:, 7] = np.arctan2(np.sin(curv), np.cos(curv))
    return f


def normalize_features(f: np.ndarray) -> np.ndarray:
    """Per-sample normalization: min-max on (x,y); z-score on the rest."""
    if len(f) == 0:
        return f
    out = f.copy()
    for i in (0, 1):
        mn, mx = out[:, i].min(), out[:, i].max()
        out[:, i] = (out[:, i] - mn) / (mx - mn) if (mx - mn) > 1e-6 else 0.0
    for i in (2, 3, 5, 6, 7):
        std = out[:, i].std()
        if std > 1e-6:
            out[:, i] = (out[:, i] - out[:, i].mean()) / std
    return out


def preprocess_strokes(strokes: list[np.ndarray], max_len: int | None = None) -> np.ndarray:
    max_len = max_len or DATA_CONFIG['max_seq_len']
    f = normalize_features(compute_features(strokes_to_sequence(strokes)))
    if len(f) >= max_len:
        return f[:max_len]
    pad = np.zeros((max_len - len(f), 8), np.float32)
    return np.vstack([f, pad])


def preprocess_batch(strokes_list: list[list[np.ndarray]],
                     max_len: int | None = None) -> np.ndarray:
    return np.stack([preprocess_strokes(s, max_len) for s in strokes_list], axis=0)
