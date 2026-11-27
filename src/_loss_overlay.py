"""Generate Scratch-vs-Warmstart loss + accuracy overlay figures, per variant.

Reads saved history JSONs from histories/ and produces one figure per variant
in plots/. Equivalent in spirit to Figs 8/9 of Molavi & BabaAli (2024) — they
overlay positional-encoding choices; we overlay training regime (scratch vs
warmstart) on the same hybrid architecture.

    python -m src._loss_overlay              # all variants found
    TOP_K=100 python -m src._loss_overlay    # only top-100
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from .config import DIRS, get_variant


def _load_history(experiment: str, seed: int, variant: str) -> dict | None:
    safe = experiment.replace('+', '_').replace('/', '_')  # same rule as artifact_path
    p = DIRS['histories'] / f'{safe}__{variant}__seed{seed}.json'
    if not p.exists():
        return None
    with open(p, 'r') as f:
        return json.load(f)


def _mean_curve(experiments_seeds_histories, key, n_epochs):
    """Stack curves padded/truncated to n_epochs; return (mean, std) of shape (n_epochs,)."""
    arr = np.full((len(experiments_seeds_histories), n_epochs), np.nan)
    for i, h in enumerate(experiments_seeds_histories):
        v = h.get(key, [])
        L = min(len(v), n_epochs)
        arr[i, :L] = v[:L]
    mean = np.nanmean(arr, axis=0)
    std  = np.nanstd(arr, axis=0)
    return mean, std


def make_overlay(variant: str | None = None,
                 seeds=(42, 123, 2025),
                 max_epochs: int = 30) -> Path | None:
    variant = variant or get_variant()
    scratch = [_load_history('Hybrid-GRU-Scratch+Aug', s, variant) for s in seeds]
    warm    = [_load_history('Hybrid-GRU-Warmstart+Aug', s, variant) for s in seeds]
    scratch = [h for h in scratch if h]
    warm    = [h for h in warm if h]
    if not scratch or not warm:
        print(f'[overlay] variant={variant}: missing histories '
              f'(scratch={len(scratch)}, warm={len(warm)}). Skipping.')
        return None

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    for ax, key, title, ylabel in [
        (axes[0], 'val_loss',     'Validation loss',     'loss'),
        (axes[1], 'val_accuracy', 'Validation accuracy', 'accuracy'),
    ]:
        m_s, s_s = _mean_curve(scratch, key, max_epochs)
        m_w, s_w = _mean_curve(warm,    key, max_epochs)
        xs = np.arange(max_epochs) + 1
        ax.plot(xs, m_s, color='C3', linewidth=2, label='Hybrid-GRU (scratch)')
        ax.fill_between(xs, m_s - s_s, m_s + s_s, color='C3', alpha=0.15)
        ax.plot(xs, m_w, color='C0', linewidth=2, label='Hybrid-GRU (warm-start)')
        ax.fill_between(xs, m_w - s_w, m_w + s_w, color='C0', alpha=0.15)
        ax.set_xlabel('Epoch'); ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')

    fig.suptitle(f'Scratch vs. Warm-start  —  {variant.upper()}', y=1.02)
    fig.tight_layout()
    out = DIRS['plots'] / f'99_scratch_vs_warmstart_{variant}.png'
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    print(f'[overlay] saved → {out}')
    return out


def main():
    # try both variants if present
    for v in ('top50', 'top100'):
        make_overlay(variant=v)


if __name__ == '__main__':
    main()
