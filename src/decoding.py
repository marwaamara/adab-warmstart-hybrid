"""CTC decoding helpers: greedy + beam-search, plus CER/WER on a corpus."""
from __future__ import annotations

import numpy as np
import tensorflow as tf

from .metrics import levenshtein


def greedy_decode(logits: np.ndarray, input_lens: np.ndarray) -> list[list[int]]:
    """Greedy CTC decoding: per-frame argmax → collapse repeats → drop blanks.

    logits     : (B, T, V)
    input_lens : (B,)
    """
    out: list[list[int]] = []
    preds = logits.argmax(axis=-1)
    for b in range(preds.shape[0]):
        L = int(input_lens[b]) if input_lens is not None else preds.shape[1]
        seq = preds[b, :L]
        # collapse repeats
        collapsed: list[int] = []
        prev = -1
        for s in seq:
            si = int(s)
            if si != prev:
                if si != 0:  # blank
                    collapsed.append(si)
                prev = si
        out.append(collapsed)
    return out


def beam_decode(logits: np.ndarray, input_lens: np.ndarray,
                beam_width: int = 10) -> list[list[int]]:
    """tf.nn.ctc_beam_search_decoder wrapper (CPU)."""
    # tf expects (T, B, V)
    log_probs = np.transpose(logits, (1, 0, 2)).astype(np.float32)
    log_probs = tf.nn.log_softmax(log_probs).numpy()
    decoded, _ = tf.nn.ctc_beam_search_decoder(
        inputs=tf.constant(log_probs),
        sequence_length=tf.constant(input_lens.astype(np.int32)),
        beam_width=beam_width,
        top_paths=1,
    )
    sparse = decoded[0]
    dense = tf.sparse.to_dense(sparse, default_value=-1).numpy()
    out: list[list[int]] = []
    for row in dense:
        out.append([int(v) for v in row if v >= 0])
    return out


def cer_wer_corpus(pred_strings: list[str], true_strings: list[str]) -> dict:
    """Aggregate CER (char-level) + WER (word-level) over a list of pairs.

    CER = Σ levenshtein(pred, true) / Σ |true|
    WER = Σ word-edit-distance(pred_words, true_words) / Σ #true_words
    """
    total_chars, total_char_edits = 0, 0
    total_words, total_word_edits = 0, 0
    for p, t in zip(pred_strings, true_strings):
        total_chars += len(t)
        total_char_edits += levenshtein(p, t)
        tw = t.split(); pw = p.split()
        total_words += len(tw)
        total_word_edits += _levenshtein_lists(pw, tw)
    return {
        'cer': float(total_char_edits / total_chars) if total_chars else 0.0,
        'wer': float(total_word_edits / total_words) if total_words else 0.0,
        'total_chars': int(total_chars),
        'total_words': int(total_words),
    }


def _levenshtein_lists(a: list, b: list) -> int:
    """Edit distance with tokens (here: words) instead of chars."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a):
        cur = [i + 1]
        for j, cb in enumerate(b):
            cur.append(min(prev[j + 1] + 1, cur[j] + 1,
                           prev[j] + (ca != cb)))
        prev = cur
    return prev[-1]
