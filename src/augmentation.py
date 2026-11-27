"""Online handwriting augmentation: geometric, jitter, dropout, temporal resample.

Augmentation is applied at the *stroke* level (raw 2D points), then re-featurized.
"""
from __future__ import annotations

import random

import numpy as np

from .config import AUG_CONFIG


def geometric_transform(strokes, scale_range, rotate_range):
    scale = np.random.uniform(*scale_range)
    angle = np.radians(np.random.uniform(*rotate_range))
    rot = np.array([[np.cos(angle), -np.sin(angle)],
                    [np.sin(angle),  np.cos(angle)]], dtype=np.float32)
    return [(s.copy() * scale) @ rot.T for s in strokes]


def velocity_jitter(strokes, noise_std):
    out = []
    for s in strokes:
        out.append(s.copy() + np.random.normal(0, noise_std, s.shape).astype(np.float32))
    return out


def stroke_dropout(strokes, drop_prob):
    out = []
    for s in strokes:
        if len(s) <= 3:
            out.append(s.copy()); continue
        mask = np.random.random(len(s)) > drop_prob
        mask[0] = True; mask[-1] = True
        out.append(s[mask].copy())
    return out


def temporal_resample(strokes, speed_factor):
    factor = np.random.uniform(*speed_factor)
    out = []
    for s in strokes:
        if len(s) <= 2:
            out.append(s.copy()); continue
        new_len = max(2, int(len(s) * factor))
        idx = np.linspace(0, len(s) - 1, new_len)
        rs = np.zeros((new_len, 2), dtype=np.float32)
        rs[:, 0] = np.interp(idx, np.arange(len(s)), s[:, 0])
        rs[:, 1] = np.interp(idx, np.arange(len(s)), s[:, 1])
        out.append(rs)
    return out


def augment_one(strokes, n_augmentations: int | None = None):
    cfg = AUG_CONFIG
    n_augmentations = cfg['n_augmentations_per_sample'] if n_augmentations is None else n_augmentations
    transforms = [
        lambda s: geometric_transform(s, cfg['scale_range'], cfg['rotate_range']),
        lambda s: velocity_jitter(s, cfg['jitter_std']),
        lambda s: stroke_dropout(s, cfg['drop_prob']),
        lambda s: temporal_resample(s, cfg['speed_factor']),
    ]
    augmented = []
    for _ in range(n_augmentations):
        chosen = random.sample(transforms, np.random.randint(1, 3))
        aug = [s.copy() for s in strokes]
        for t in chosen:
            aug = t(aug)
        augmented.append(aug)
    return augmented


def build_augmented_train(strokes_train: list[list[np.ndarray]],
                          y_train: np.ndarray) -> tuple[list, np.ndarray]:
    """Return (strokes_list, labels) including originals + augmentations."""
    out_s: list[list[np.ndarray]] = list(strokes_train)
    out_y: list[int] = list(y_train)
    for s, y in zip(strokes_train, y_train):
        for aug in augment_one(s):
            out_s.append(aug)
            out_y.append(int(y))
    return out_s, np.array(out_y, dtype=np.int64)
