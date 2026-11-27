"""Keras model builders. All layers have stable names so warm-start can transfer
weights between siblings (CNN-BiGRU ↔ Hybrid-GRU, CNN-BiLSTM ↔ Hybrid-LSTM).

Naming contract for warm-start:
    conv1, bn1, conv2, bn2, rnn1, rnn2 — shared front-end
    classifier_*                       — head, NOT transferred (shape may differ)
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model


def _positional_encoding_np(length: int, d_model: int) -> np.ndarray:
    pos = np.arange(length)[:, None]
    i = np.arange(d_model)[None, :]
    angles = pos / np.power(10000.0, (2 * (i // 2)) / d_model)
    pe = np.zeros((length, d_model), dtype=np.float32)
    pe[:, 0::2] = np.sin(angles[:, 0::2])
    pe[:, 1::2] = np.cos(angles[:, 1::2])
    return pe[None]  # (1, length, d_model)


@tf.keras.utils.register_keras_serializable()
class AddPositionalEncoding(layers.Layer):
    def __init__(self, length: int, d_model: int, **kwargs):
        super().__init__(**kwargs)
        self.length = int(length)
        self.d_model = int(d_model)
        self.pe = tf.constant(_positional_encoding_np(length, d_model),
                              dtype=tf.float32)

    def call(self, x):
        return x + self.pe[:, :tf.shape(x)[1]]

    def get_config(self):
        cfg = super().get_config()
        cfg.update({'length': self.length, 'd_model': self.d_model})
        return cfg


def _cnn_stem(x, name_prefix=''):
    p = name_prefix
    x = layers.Conv1D(32, 5, padding='same', name=f'{p}conv1')(x)
    x = layers.BatchNormalization(name=f'{p}bn1')(x)
    x = layers.ReLU(name=f'{p}relu1')(x)
    x = layers.MaxPooling1D(pool_size=2, name=f'{p}pool1')(x)
    x = layers.Conv1D(64, 5, padding='same', name=f'{p}conv2')(x)
    x = layers.BatchNormalization(name=f'{p}bn2')(x)
    x = layers.ReLU(name=f'{p}relu2')(x)
    x = layers.MaxPooling1D(pool_size=2, name=f'{p}pool2')(x)
    return x


def _stacked_birnn(x, kind: str, hidden=64, dropout=0.3):
    """Two stacked bidirectional RNN layers, named rnn1 / rnn2."""
    Cell = layers.GRU if kind == 'gru' else layers.LSTM
    x = layers.Bidirectional(
        Cell(hidden, return_sequences=True, dropout=dropout),
        name='rnn1')(x)
    x = layers.Bidirectional(
        Cell(hidden, return_sequences=True, dropout=dropout),
        name='rnn2')(x)
    return x


# ---------------- Plain RNN baselines ----------------
def build_birnn(kind: str, max_len: int, feature_dim: int,
                num_classes: int, hidden=64, dropout=0.3) -> Model:
    inp = layers.Input(shape=(max_len, feature_dim), name='input')
    x = _stacked_birnn(inp, kind, hidden=hidden, dropout=dropout)
    x = layers.GlobalAveragePooling1D(name='gap')(x)
    x = layers.Dropout(dropout, name='classifier_dropout')(x)
    out = layers.Dense(num_classes, name='classifier_dense')(x)
    return Model(inp, out, name=f'Bi{kind.upper()}')


# ---------------- CNN-BiRNN baselines (pretrained sources for warm-start) ----
def build_cnn_birnn(kind: str, max_len: int, feature_dim: int,
                    num_classes: int, hidden=64, dropout=0.3) -> Model:
    inp = layers.Input(shape=(max_len, feature_dim), name='input')
    x = _cnn_stem(inp)
    x = _stacked_birnn(x, kind, hidden=hidden, dropout=dropout)
    x = layers.GlobalAveragePooling1D(name='gap')(x)
    x = layers.Dropout(dropout, name='classifier_dropout')(x)
    feat = layers.Dense(hidden, activation='relu', name='penultimate')(x)
    out = layers.Dense(num_classes, name='classifier_dense')(feat)
    return Model(inp, out, name=f'CNN-Bi{kind.upper()}')


# ---------------- Hybrid CNN-BiRNN-Transformer ----------------
def _transformer_encoder_layer(x, d_model, n_heads, dim_ff, dropout, name):
    attn = layers.MultiHeadAttention(num_heads=n_heads, key_dim=d_model // n_heads,
                                     dropout=dropout, name=f'{name}_mha')(x, x)
    x = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln1')(x + attn)
    ffn = layers.Dense(dim_ff, activation='gelu', name=f'{name}_ffn1')(x)
    ffn = layers.Dense(d_model, name=f'{name}_ffn2')(ffn)
    ffn = layers.Dropout(dropout, name=f'{name}_ffn_drop')(ffn)
    x = layers.LayerNormalization(epsilon=1e-6, name=f'{name}_ln2')(x + ffn)
    return x


def build_hybrid(kind: str, max_len: int, feature_dim: int, num_classes: int,
                 hidden=64, n_heads=4, n_transformer=2,
                 d_model=128, dim_ff=256, dropout=0.3) -> Model:
    """CNN → BiRNN → linear-proj → +PE → Transformer × N → mean → MLP head.

    Layer names match CNN-BiRNN siblings so warm-start can transfer weights.
    """
    inp = layers.Input(shape=(max_len, feature_dim), name='input')
    x = _cnn_stem(inp)
    x = _stacked_birnn(x, kind, hidden=hidden, dropout=dropout)
    x = layers.Dense(d_model, name='proj')(x)

    # Positional encoding (length after CNN pooling = max_len // 4)
    seq_len = max_len // 4
    x = AddPositionalEncoding(seq_len, d_model, name='posenc')(x)
    x = layers.Dropout(dropout, name='posenc_drop')(x)

    for i in range(n_transformer):
        x = _transformer_encoder_layer(x, d_model, n_heads, dim_ff, dropout,
                                       name=f'tx{i+1}')

    x = layers.GlobalAveragePooling1D(name='gap_tx')(x)
    x = layers.Dropout(dropout, name='classifier_dropout')(x)
    feat = layers.Dense(d_model // 2, activation='gelu', name='penultimate')(x)
    out = layers.Dense(num_classes, name='classifier_dense')(feat)
    return Model(inp, out, name=f'Hybrid-{kind.upper()}')


# ---------------- Warm-start helper ----------------
TRANSFERABLE_LAYER_PREFIXES = (
    'conv1', 'bn1', 'conv2', 'bn2', 'rnn1', 'rnn2',
)


def transfer_weights(source: Model, target: Model) -> list[str]:
    """Copy weights for every layer in target whose name+shape matches the source.

    Returns the list of transferred layer names. Skips classifier_* / penultimate
    / projection / transformer layers automatically (they only exist in target).
    """
    src_by_name = {l.name: l for l in source.layers}
    transferred: list[str] = []
    for layer in target.layers:
        if not layer.name.startswith(TRANSFERABLE_LAYER_PREFIXES):
            continue
        if layer.name not in src_by_name:
            continue
        src = src_by_name[layer.name]
        src_w = src.get_weights()
        tgt_w = layer.get_weights()
        if len(src_w) != len(tgt_w):
            continue
        if any(a.shape != b.shape for a, b in zip(src_w, tgt_w)):
            continue
        layer.set_weights(src_w)
        transferred.append(layer.name)
    return transferred


# ---------------- Factory dispatched by experiment name ----------------
def build_model(experiment: str, max_len: int, feature_dim: int,
                num_classes: int) -> Model:
    e = experiment
    if 'BiGRU' in e and 'CNN' not in e and 'Hybrid' not in e:
        return build_birnn('gru', max_len, feature_dim, num_classes)
    if 'BiLSTM' in e and 'CNN' not in e and 'Hybrid' not in e:
        return build_birnn('lstm', max_len, feature_dim, num_classes)
    if e.startswith('CNN-BiGRU'):
        return build_cnn_birnn('gru', max_len, feature_dim, num_classes)
    if e.startswith('CNN-BiLSTM'):
        return build_cnn_birnn('lstm', max_len, feature_dim, num_classes)
    if 'GRU' in e and 'Hybrid' in e:
        return build_hybrid('gru', max_len, feature_dim, num_classes)
    if 'LSTM' in e and 'Hybrid' in e:
        return build_hybrid('lstm', max_len, feature_dim, num_classes)
    raise ValueError(f'Unknown experiment: {experiment}')
