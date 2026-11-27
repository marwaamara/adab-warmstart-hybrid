"""End-to-end experiment orchestrator: data → model → train → evaluate → save.

Each call to `run_experiment(name, seed, ...)` produces a full set of artifacts
for ONE (architecture, seed) pair. Notebooks call this in a loop over SEEDS.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import (
    DATA_CONFIG, DIRS, SEEDS, TRAIN_CONFIG, artifact_path,
    splits_dir, get_variant,
)
from .reproducibility import set_global_seed, capture_env
from .data import make_or_load_splits
from .preprocessing import preprocess_batch
from .augmentation import build_augmented_train
from .models import build_model, transfer_weights
from .training import fit_model, measure_inference_time
from .metrics import (
    compute_metrics, per_class_report, save_metrics, save_predictions_csv,
    confusion_matrices, compute_cer_wer,
)
from .plotting import (
    plot_learning_curves, plot_confusion_matrix, plot_misclassified_summary,
    plot_embedding_2d,
)
from .embeddings import extract_penultimate, project_pca, project_tsne


def _materialize_arrays(splits: dict) -> dict:
    """Apply preprocessing+augmentation. Cached on disk to avoid recompute."""
    cache = splits_dir() / 'features_cache.npz'
    if cache.exists():
        arr = np.load(cache, allow_pickle=False)
        return {k: arr[k] for k in arr.files}

    X_strokes = splits['X_strokes']
    y_all     = splits['y_all']
    tr_idx, va_idx, te_idx = splits['train_idx'], splits['val_idx'], splits['test_idx']

    print('[features] building train_aug ...')
    strokes_train = [X_strokes[i] for i in tr_idx]
    y_train       = y_all[tr_idx]
    s_aug, y_aug  = build_augmented_train(strokes_train, y_train)
    X_train_aug   = preprocess_batch(s_aug)
    y_train_aug   = y_aug

    print('[features] building val/test ...')
    X_val  = preprocess_batch([X_strokes[i] for i in va_idx])
    y_val  = y_all[va_idx]
    X_test = preprocess_batch([X_strokes[i] for i in te_idx])
    y_test = y_all[te_idx]

    np.savez(cache,
             X_train_aug=X_train_aug, y_train_aug=y_train_aug,
             X_val=X_val, y_val=y_val,
             X_test=X_test, y_test=y_test)
    print(f"[features] cached → {cache}")
    return {'X_train_aug': X_train_aug, 'y_train_aug': y_train_aug,
            'X_val': X_val, 'y_val': y_val,
            'X_test': X_test, 'y_test': y_test}


def _save_env_once():
    p = DIRS['configs'] / 'environment.json'
    if not p.exists():
        capture_env(str(p))


def run_experiment(experiment: str, seed: int,
                   warmstart_from: str | None = None) -> dict:
    """Train ONE seed of an experiment end-to-end.

    Parameters
    ----------
    experiment : str
        Label used in artifact filenames (e.g. 'CNN-BiGRU+Aug').
    seed : int
        Random seed for this run.
    warmstart_from : str | None
        If given, load the saved checkpoint of that experiment+seed and
        transfer matching front-end layer weights into the target model
        before training.

    Returns
    -------
    dict with all metric values + artifact paths.
    """
    _save_env_once()
    set_global_seed(seed)

    # --- data ---
    splits = make_or_load_splits()
    arrays = _materialize_arrays(splits)
    num_classes = splits['num_classes']

    # --- model ---
    model = build_model(experiment,
                        max_len=DATA_CONFIG['max_seq_len'],
                        feature_dim=DATA_CONFIG['feature_dim'],
                        num_classes=num_classes)

    transferred: list[str] = []
    if warmstart_from is not None:
        src_path = Path(artifact_path('checkpoints', warmstart_from, seed, '_best.keras'))
        if not src_path.exists():
            raise FileNotFoundError(
                f"warm-start source not found: {src_path}. "
                f"Run experiment '{warmstart_from}' seed={seed} first.")
        src = tf.keras.models.load_model(src_path, compile=False)
        transferred = transfer_weights(src, model)
        print(f"   [warmstart] transferred {len(transferred)} layers from {warmstart_from}: {transferred}")

    n_params = int(model.count_params())
    trainable_params = int(sum(np.prod(v.shape) for v in model.trainable_weights))

    # --- train ---
    fit_out = fit_model(
        model, arrays['X_train_aug'], arrays['y_train_aug'],
        arrays['X_val'], arrays['y_val'], experiment, seed,
    )
    model = fit_out['model']
    history = fit_out['history']

    # --- evaluate ---
    logits = model.predict(arrays['X_test'], batch_size=TRAIN_CONFIG['batch_size'], verbose=0)
    proba = tf.nn.softmax(logits, axis=-1).numpy()
    y_pred = proba.argmax(axis=1).astype(np.int64)
    y_test = arrays['y_test']

    metrics = compute_metrics(y_test, y_pred, proba)
    cer_wer = compute_cer_wer(y_test, y_pred, splits['idx2label'])
    metrics.update(cer_wer)
    inf_ms = measure_inference_time(model, arrays['X_test'])
    metrics.update({
        'experiment': experiment, 'seed': seed,
        'variant': get_variant(),
        'n_params': n_params, 'trainable_params': trainable_params,
        'train_time_s': fit_out['train_time_s'],
        'inference_ms_per_sample': inf_ms,
        'epochs_run': history.get('stopped_epoch'),
        'warmstart_from': warmstart_from,
        'warmstart_transferred_layers': transferred,
    })

    # --- save all artifacts ---
    save_metrics(metrics, artifact_path('metrics', experiment, seed, '.json'))

    preds_df = save_predictions_csv(
        y_test, y_pred, proba, splits['idx2label'],
        artifact_path('predictions', experiment, seed, '.csv'))

    pcr = per_class_report(y_test, y_pred, splits['idx2label'])
    pcr.to_csv(artifact_path('metrics', experiment, seed, '_per_class.csv'),
               index=False, encoding='utf-8')

    cm_raw, cm_norm = confusion_matrices(y_test, y_pred, num_classes)
    np.save(artifact_path('confusion_matrices', experiment, seed, '_raw.npy'), cm_raw)
    np.save(artifact_path('confusion_matrices', experiment, seed, '_norm.npy'), cm_norm)

    class_names = [splits['idx2label'][i] for i in range(num_classes)]
    plot_confusion_matrix(cm_raw, class_names,
                          artifact_path('plots', experiment, seed, '_cm_raw.png'),
                          normalized=False,
                          title=f'{experiment} seed={seed} — raw CM')
    plot_confusion_matrix(cm_norm, class_names,
                          artifact_path('plots', experiment, seed, '_cm_norm.png'),
                          normalized=True,
                          title=f'{experiment} seed={seed} — normalized CM')

    plot_learning_curves(history,
                         artifact_path('plots', experiment, seed, '_curves.png'),
                         title=f'{experiment} seed={seed}')

    plot_misclassified_summary(preds_df,
                               artifact_path('plots', experiment, seed, '_errors.png'))

    # Embeddings — extract penultimate features on test set, save + plot.
    try:
        feats = extract_penultimate(model, arrays['X_test'])
        np.save(artifact_path('embeddings', experiment, seed, '_test_feats.npy'), feats)
        pca = project_pca(feats)
        plot_embedding_2d(pca, y_test, splits['idx2label'],
                          artifact_path('plots', experiment, seed, '_pca.png'),
                          title=f'{experiment} seed={seed} — PCA')
        if len(feats) >= 30:  # t-SNE is meaningless for very small N
            tsne = project_tsne(feats)
            plot_embedding_2d(tsne, y_test, splits['idx2label'],
                              artifact_path('plots', experiment, seed, '_tsne.png'),
                              title=f'{experiment} seed={seed} — t-SNE')
    except Exception as e:
        print(f"   [embedding] skipped: {e}")

    # Final-model snapshot (best checkpoint is already saved by ModelCheckpoint).
    model_path = artifact_path('models', experiment, seed, '_final.keras')
    model.save(model_path)

    # Save the run-time config so this exact run is reproducible.
    cfg_path = artifact_path('configs', experiment, seed, '.json')
    with open(cfg_path, 'w', encoding='utf-8') as f:
        json.dump({
            'experiment': experiment, 'seed': seed,
            'warmstart_from': warmstart_from,
            'data':  DATA_CONFIG, 'train': TRAIN_CONFIG,
        }, f, indent=2, default=str)

    return metrics


def run_multi_seed(experiment: str, seeds=SEEDS,
                   warmstart_from: str | None = None) -> list[dict]:
    out = []
    for s in seeds:
        print(f"\n=== {experiment} | seed {s} ===")
        out.append(run_experiment(experiment, s, warmstart_from=warmstart_from))
    return out
