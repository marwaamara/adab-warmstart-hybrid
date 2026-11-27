"""CTC-head versions of the CNN-BiRNN and Hybrid models.

Layer names match the ADAB-side models (conv1, bn1, conv2, bn2, rnn1, rnn2) so
that `transfer_weights(source, target)` from `models.py` transfers weights from
a trained CNN-BiRNN-CTC checkpoint into a Hybrid-CTC.

Input: (B, T_in, 4)  where T_in = max stroke-point sequence length.
Output: (B, T_out, V)  per-step character logits over the V-class vocabulary
(including the CTC blank at index 0). T_out = T_in / 4 because of the two
MaxPool(2) layers in the CNN stem.
"""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Model

from .models import (
    AddPositionalEncoding, _cnn_stem, _stacked_birnn,
    _transformer_encoder_layer,
)


def build_ctc_cnn_birnn(kind: str, max_T_in: int, vocab_size: int,
                        feature_dim: int = 4, hidden: int = 64,
                        dropout: float = 0.3) -> Model:
    """CNN-BiRNN-CTC: emits per-time-step char logits, no aggregation."""
    inp = layers.Input(shape=(max_T_in, feature_dim), name='input')
    x = _cnn_stem(inp)                                     # → (B, T/4, 64)
    x = _stacked_birnn(x, kind, hidden=hidden, dropout=dropout)
    x = layers.Dropout(dropout, name='ctc_dropout')(x)
    out = layers.Dense(vocab_size, name='classifier_dense')(x)  # logits (no softmax — CTC handles it)
    return Model(inp, out, name=f'CTC-CNN-Bi{kind.upper()}')


def build_ctc_hybrid(kind: str, max_T_in: int, vocab_size: int,
                     feature_dim: int = 4, hidden: int = 64, n_heads: int = 4,
                     n_transformer: int = 2, d_model: int = 128,
                     dim_ff: int = 256, dropout: float = 0.3) -> Model:
    """CNN + BiRNN + Transformer encoder + per-step CTC head."""
    inp = layers.Input(shape=(max_T_in, feature_dim), name='input')
    x = _cnn_stem(inp)
    x = _stacked_birnn(x, kind, hidden=hidden, dropout=dropout)
    x = layers.Dense(d_model, name='proj')(x)
    seq_len = max_T_in // 4
    x = AddPositionalEncoding(seq_len, d_model, name='posenc')(x)
    x = layers.Dropout(dropout, name='posenc_drop')(x)
    for i in range(n_transformer):
        x = _transformer_encoder_layer(x, d_model, n_heads, dim_ff, dropout,
                                       name=f'tx{i+1}')
    x = layers.Dropout(dropout, name='ctc_dropout')(x)
    out = layers.Dense(vocab_size, name='classifier_dense')(x)
    return Model(inp, out, name=f'CTC-Hybrid-{kind.upper()}')


def build_ctc_model(experiment: str, max_T_in: int, vocab_size: int) -> Model:
    """Factory dispatched by KHATT experiment label."""
    e = experiment
    if 'Hybrid' in e and 'GRU' in e:
        return build_ctc_hybrid('gru', max_T_in, vocab_size)
    if 'Hybrid' in e and 'LSTM' in e:
        return build_ctc_hybrid('lstm', max_T_in, vocab_size)
    if 'CNN-BiGRU' in e:
        return build_ctc_cnn_birnn('gru', max_T_in, vocab_size)
    if 'CNN-BiLSTM' in e:
        return build_ctc_cnn_birnn('lstm', max_T_in, vocab_size)
    raise ValueError(f'Unknown CTC experiment label: {experiment}')
