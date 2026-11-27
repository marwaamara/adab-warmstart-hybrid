"""CTC training loop. Custom because Keras' loss API doesn't take 4 tensors
(y_true, y_pred, input_len, label_len) directly without verbose model gymnastics.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from .config import TRAIN_CONFIG, artifact_path
from .decoding import greedy_decode, cer_wer_corpus


def ctc_loss(y_true, y_pred, input_lens, label_lens):
    """tf.nn.ctc_loss (V2) — supports explicit blank_index=0 to match our vocab.

    Args:
        y_true     (B, L_y)  int32 — padded label indices, blank=0 at unused slots
        y_pred     (B, T, V) float — raw logits (NOT log-softmaxed; TF will do it)
        input_lens (B,) int — true logit time-steps
        label_lens (B,) int — true label lengths
    """
    loss = tf.nn.ctc_loss(
        labels=tf.cast(y_true, tf.int32),
        logits=tf.cast(y_pred, tf.float32),
        label_length=tf.cast(label_lens, tf.int32),
        logit_length=tf.cast(input_lens, tf.int32),
        blank_index=0,
        logits_time_major=False,
    )
    return tf.reduce_mean(loss)


def _strings_from_padded(y_padded, y_lens, vocab_inv):
    """Reconstruct ground-truth strings from padded int arrays."""
    out: list[str] = []
    for row, L in zip(y_padded, y_lens):
        out.append(''.join(vocab_inv.get(int(c), '') for c in row[:L] if int(c) != 0))
    return out


def _decode_to_strings(logits, input_lens, vocab_inv):
    seqs = greedy_decode(logits, input_lens)
    return [''.join(vocab_inv.get(int(c), '') for c in s) for s in seqs]


def fit_ctc(model: tf.keras.Model,
            data: dict,
            experiment: str, seed: int,
            epochs: int | None = None,
            batch_size: int | None = None) -> dict:
    """Train CTC model.  data must contain: X_train, Y_train, lenX_train,
    lenY_train, and same for val.  Best checkpoint saved by val CER.
    """
    epochs = epochs or TRAIN_CONFIG['epochs']
    batch_size = batch_size or TRAIN_CONFIG['batch_size']
    ckpt_path = Path(artifact_path('checkpoints', experiment, seed, '_best.keras'))
    hist_path = Path(artifact_path('histories',   experiment, seed, '.json'))

    if ckpt_path.exists() and hist_path.exists():
        print(f"   [resume] {experiment} seed={seed}: loading {ckpt_path.name}")
        model = tf.keras.models.load_model(ckpt_path, compile=False)
        with open(hist_path, 'r') as f:
            history = json.load(f)
        return {'model': model, 'history': history,
                'train_time_s': history.get('train_time_s', 0.0)}

    opt = tf.keras.optimizers.AdamW(
        learning_rate=TRAIN_CONFIG['learning_rate'],
        weight_decay=TRAIN_CONFIG['weight_decay'],
        clipnorm=TRAIN_CONFIG['clipnorm'])

    Xtr, Ytr, LXtr, LYtr = data['X_train'], data['Y_train'], data['lenX_train'], data['lenY_train']
    Xva, Yva, LXva, LYva = data['X_val'],   data['Y_val'],   data['lenX_val'],   data['lenY_val']
    n_train = len(Xtr)

    history = {'loss': [], 'val_cer': [], 'val_wer': []}
    best_cer = float('inf')
    patience_left = TRAIN_CONFIG['patience']

    # T_out (post-CNN) is T_in / 4 — Hybrid+CTC stem has two pool(2).
    T_in = Xtr.shape[1]
    T_out = T_in // 4

    @tf.function
    def train_step(x, y, lx, ly):
        with tf.GradientTape() as tape:
            logits = model(x, training=True)
            # logit time = T_out; clamp lx to T_out scale
            lx_logit = tf.minimum(tf.cast(lx, tf.int32) // 4, T_out)
            loss = ctc_loss(y, logits, lx_logit, ly)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    t0 = time.time()
    for ep in range(epochs):
        # shuffle each epoch (deterministic per seed via tf RNG)
        perm = np.random.RandomState(seed + ep).permutation(n_train)
        ep_loss = 0.0
        for i in range(0, n_train, batch_size):
            bi = perm[i:i + batch_size]
            x = tf.constant(Xtr[bi]); y = tf.constant(Ytr[bi])
            lx = tf.constant(LXtr[bi]); ly = tf.constant(LYtr[bi])
            ep_loss += float(train_step(x, y, lx, ly)) * len(bi)
        ep_loss /= n_train

        # ---- validation CER ----
        val_logits = model.predict(Xva, batch_size=batch_size, verbose=0)
        lx_va = np.minimum(LXva // 4, val_logits.shape[1])
        pred_strs = _decode_to_strings(val_logits, lx_va, data['vocab_inv'])
        true_strs = _strings_from_padded(Yva, LYva, data['vocab_inv'])
        cw = cer_wer_corpus(pred_strs, true_strs)
        history['loss'].append(ep_loss)
        history['val_cer'].append(cw['cer'])
        history['val_wer'].append(cw['wer'])
        print(f'  ep {ep+1:>2}/{epochs}  loss={ep_loss:.3f}  '
              f'val_CER={cw["cer"]:.4f}  val_WER={cw["wer"]:.4f}')

        if cw['cer'] < best_cer - 1e-4:
            best_cer = cw['cer']
            patience_left = TRAIN_CONFIG['patience']
            model.save(ckpt_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print('  early stopping')
                break

    train_time = time.time() - t0
    history['train_time_s'] = train_time
    history['stopped_epoch'] = len(history['loss'])
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with open(hist_path, 'w') as f:
        json.dump(history, f, indent=2)

    if ckpt_path.exists():
        model = tf.keras.models.load_model(ckpt_path, compile=False)
    return {'model': model, 'history': history, 'train_time_s': train_time}
