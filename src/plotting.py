"""Plot helpers — all save to disk (no plt.show in headless runs)."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

sns.set_theme(context='paper', style='whitegrid')


def plot_learning_curves(history: dict, out_path: str, title: str = ''):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history.get('loss', []), label='train')
    axes[0].plot(history.get('val_loss', []), label='val')
    axes[0].set_title('Loss'); axes[0].set_xlabel('epoch'); axes[0].legend()
    axes[1].plot(history.get('accuracy', []), label='train')
    axes[1].plot(history.get('val_accuracy', []), label='val')
    axes[1].set_title('Accuracy'); axes[1].set_xlabel('epoch'); axes[1].legend()
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str],
                          out_path: str, normalized: bool = False,
                          title: str = '', max_labels: int = 60):
    fig, ax = plt.subplots(figsize=(min(0.35 * len(class_names) + 4, 18),
                                    min(0.35 * len(class_names) + 4, 18)))
    fmt = '.2f' if normalized else 'd'
    annot = len(class_names) <= max_labels
    sns.heatmap(cm, annot=annot, fmt=fmt,
                xticklabels=class_names, yticklabels=class_names,
                cmap='Blues', cbar=True, ax=ax, square=True)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('True')
    if title:
        ax.set_title(title)
    plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
    fig.tight_layout()
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_misclassified_summary(preds_df, out_path: str, top_k: int = 16):
    """For online handwriting we can't show an 'image'; instead we show the
    top-K most confident misclassifications as a table figure."""
    wrong = preds_df[preds_df['correct'] == 0].sort_values('confidence', ascending=False).head(top_k)
    if wrong.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 0.3 * len(wrong) + 1))
    ax.axis('off')
    tbl = ax.table(
        cellText=wrong[['index', 'true_label', 'pred_label', 'confidence']]
                  .round(3).astype(str).values,
        colLabels=['idx', 'true', 'pred', 'confidence'],
        loc='center', cellLoc='center',
    )
    tbl.auto_set_font_size(False); tbl.set_fontsize(9)
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160, bbox_inches='tight')
    plt.close(fig)


def plot_embedding_2d(coords: np.ndarray, labels: np.ndarray,
                      idx2label: dict, out_path: str, title: str = ''):
    fig, ax = plt.subplots(figsize=(8, 7))
    n_classes = len(np.unique(labels))
    palette = sns.color_palette('hls', n_classes)
    for i, c in enumerate(sorted(np.unique(labels))):
        mask = labels == c
        ax.scatter(coords[mask, 0], coords[mask, 1], s=12,
                   color=palette[i], label=idx2label.get(int(c), str(c)),
                   alpha=0.7, edgecolor='none')
    ax.set_title(title)
    if n_classes <= 20:
        ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), fontsize=8)
    fig.tight_layout()
    p = Path(out_path); p.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(p, dpi=160, bbox_inches='tight')
    plt.close(fig)
