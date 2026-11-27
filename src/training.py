"""Single-seed training loop with restart-safe checkpoints + callbacks."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.callbacks import (
    EarlyStopping, ModelCheckpoint, CSVLogger,
    LearningRateScheduler,
)

from .config import TRAIN_CONFIG, artifact_path


def _cosine_schedule(total_epochs: int, base_lr: float):
    def fn(epoch, lr):
        t = epoch / max(1, total_epochs - 1)
        return float(base_lr * 0.5 * (1 + np.cos(np.pi * t)))
    return fn


def make_callbacks(experiment: str, seed: int, val_metric: str = 'val_accuracy') -> list:
    ckpt_path = artifact_path('checkpoints', experiment, seed, '_best.keras')
    log_path  = artifact_path('logs',        experiment, seed, '_train.csv')
    cbs = [
        ModelCheckpoint(ckpt_path, monitor=val_metric, mode='max',
                        save_best_only=True, save_weights_only=False,
                        verbose=0),
        EarlyStopping(monitor=val_metric, mode='max',
                      patience=TRAIN_CONFIG['patience'],
                      restore_best_weights=True, verbose=0),
        CSVLogger(log_path),
    ]
    if TRAIN_CONFIG['lr_schedule'] == 'cosine':
        cbs.append(LearningRateScheduler(
            _cosine_schedule(TRAIN_CONFIG['epochs'], TRAIN_CONFIG['learning_rate']),
            verbose=0))
    return cbs


def fit_model(model: tf.keras.Model, X_train, y_train, X_val, y_val,
              experiment: str, seed: int, epochs: int | None = None) -> dict:
    """Compile + fit + return history dict (also persisted to disk via CSVLogger).

    Restart-safe: if a `_best.keras` checkpoint already exists for this
    (experiment, seed) AND a history file exists, the saved model is reloaded
    instead of retraining. Pass `force=True` (by deleting artifacts) to retrain.
    """
    ckpt_path = Path(artifact_path('checkpoints', experiment, seed, '_best.keras'))
    hist_path = Path(artifact_path('histories',   experiment, seed, '.json'))
    if ckpt_path.exists() and hist_path.exists():
        print(f"   [resume] {experiment} seed={seed}: loading {ckpt_path.name}")
        with open(hist_path, 'r') as f:
            hist = json.load(f)
        model = tf.keras.models.load_model(ckpt_path, compile=False)
        return {'model': model, 'history': hist, 'train_time_s': hist.get('train_time_s', 0.0)}

    epochs = epochs or TRAIN_CONFIG['epochs']
    opt = optimizers.AdamW(
        learning_rate=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        clipnorm=TRAIN_CONFIG['clipnorm'])
    model.compile(optimizer=opt,
                  loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True),
                  metrics=['accuracy'])

    cbs = make_callbacks(experiment, seed)
    t0 = time.time()
    h = model.fit(X_train, y_train,
                  validation_data=(X_val, y_val),
                  epochs=epochs,
                  batch_size=TRAIN_CONFIG['batch_size'],
                  callbacks=cbs, verbose=2, shuffle=True)
    train_time = time.time() - t0

    history = {k: [float(v) for v in vals] for k, vals in h.history.items()}
    history['train_time_s'] = train_time
    history['stopped_epoch'] = len(history.get('loss', []))
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)

    # Reload best (EarlyStopping has already restored best weights in-memory, but
    # the on-disk checkpoint is the canonical artifact).
    if ckpt_path.exists():
        model = tf.keras.models.load_model(ckpt_path, compile=False)

    return {'model': model, 'history': history, 'train_time_s': train_time}


def measure_inference_time(model: tf.keras.Model, X_sample: np.ndarray,
                           batch_size: int = 32, n_runs: int = 3) -> float:
    """Mean inference time per sample in milliseconds (excludes the first warm-up run)."""
    _ = model.predict(X_sample[:batch_size], verbose=0)  # warm-up
    times = []
    for _ in range(n_runs):
        t0 = time.time()
        _ = model.predict(X_sample, batch_size=batch_size, verbose=0)
        times.append((time.time() - t0) / max(1, len(X_sample)) * 1000.0)
    return float(np.mean(times))
