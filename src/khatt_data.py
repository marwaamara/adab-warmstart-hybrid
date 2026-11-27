"""Online-KHATT dataset loader for character-level CTC training.

Online-KHATT supplies pairs of (.inkml, .txt) files:
  *.inkml  — XML with one or more <trace> blocks; each trace is a comma-
             or whitespace-separated list of (x, y, [t]) points.
  *.txt    — the Arabic transcription as plain UTF-8.

Each sample is one HANDWRITTEN PHRASE (often multi-word). Transcription length
ranges from a few characters to ~160 characters.

Public partitioning used here matches Molavi & BabaAli (2024):
  - 90% of public train  → our 'train'
  - 10% of public train  → our 'dev'
  - public dev           → our 'test'   (original eval set is not public)
"""
from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from .config import DIRS


# ---- Configurable root (defaults inferred from typical Online-KHATT layouts) ----
def khatt_root() -> Path:
    """Override via env KHATT_ROOT. Default tries a couple of common layouts."""
    env = os.environ.get('KHATT_ROOT')
    if env:
        return Path(env)
    # default — relative to the journal project root
    return Path(__file__).resolve().parent.parent.parent / 'online_khatt'


def parse_inkml_xyt(inkml_path: str) -> list[list[tuple[float, float, float]]]:
    """Parse one Online-KHATT inkml → list of strokes; each stroke is a list
    of (x, y, t). t synthesized if missing.
    """
    tree = ET.parse(inkml_path)
    root = tree.getroot()
    strokes: list[list[tuple[float, float, float]]] = []
    synth_t = 0.0
    for trace in root.findall('.//{*}trace'):
        if trace.text is None:
            continue
        raw = trace.text.strip()
        tokens = raw.split(',') if ',' in raw else raw.split()
        stroke: list[tuple[float, float, float]] = []
        for tok in tokens:
            parts = tok.strip().split()
            vals = []
            for p in parts:
                try:
                    vals.append(float(p))
                except ValueError:
                    pass
            if len(vals) < 2:
                continue
            x, y = vals[0], vals[1]
            if len(vals) >= 3:
                t = vals[2]
            else:
                t = synth_t
                synth_t += 1.0
            stroke.append((x, y, t))
        if stroke:
            strokes.append(stroke)
    return strokes


def strokes_to_xyt_pen(strokes) -> np.ndarray:
    """Stack strokes into a single (N, 4) array: [x, y, t, pen_state].
    pen_state = 1 within a stroke, 0 at the boundary marker between strokes.
    """
    rows = []
    for i, st in enumerate(strokes):
        for (x, y, t) in st:
            rows.append([x, y, t, 1.0])
        # pen-up marker between strokes (skipped on the last one)
        if i < len(strokes) - 1:
            rows.append([st[-1][0], st[-1][1], st[-1][2], 0.0])
    return np.asarray(rows, dtype=np.float32) if rows else np.zeros((0, 4), np.float32)


def collect_pairs(root: Path) -> list[tuple[Path, Path]]:
    """Find all (.inkml, .txt) pairs under root (recursively)."""
    pairs: list[tuple[Path, Path]] = []
    for ink in sorted(root.rglob('*.inkml')):
        txt = ink.with_suffix('.txt')
        if txt.exists():
            pairs.append((ink, txt))
    return pairs


def load_khatt(max_samples: int | None = None) -> list[dict]:
    """Return list of dicts {strokes_xyt: List[stroke], transcription: str}."""
    root = khatt_root()
    if not root.exists():
        raise FileNotFoundError(
            f"Online-KHATT root not found at {root}. "
            "Set KHATT_ROOT env var or place the dataset under "
            "<project-parent>/online_khatt/.")
    pairs = collect_pairs(root)
    if max_samples is not None:
        pairs = pairs[:max_samples]
    out: list[dict] = []
    for ink, txt in pairs:
        try:
            strokes = parse_inkml_xyt(str(ink))
            with open(txt, 'r', encoding='utf-8') as f:
                trans = f.read().strip()
            # Strip BOM if present
            if trans.startswith('﻿'):
                trans = trans[1:]
            if strokes and trans:
                out.append({'strokes': strokes, 'transcription': trans,
                            'source': str(ink)})
        except Exception:
            continue
    return out


# ---- Character vocabulary ----
PAD_TOKEN = '<pad>'
BLANK_TOKEN = '<blank>'   # CTC blank — kept at index 0 by Keras CTC convention


def build_vocab(samples: list[dict]) -> dict:
    """Return {char→idx} where idx 0 is reserved for CTC blank.
    All transcription characters are added including spaces and punctuation.
    """
    chars: set[str] = set()
    for s in samples:
        chars.update(s['transcription'])
    # deterministic order
    sorted_chars = sorted(chars)
    vocab = {BLANK_TOKEN: 0}
    for i, c in enumerate(sorted_chars, start=1):
        vocab[c] = i
    return vocab


def encode_transcription(text: str, vocab: dict, oov_skip: bool = True) -> np.ndarray:
    out = []
    for c in text:
        if c in vocab:
            out.append(vocab[c])
        elif not oov_skip:
            out.append(0)  # treat OOV as blank
    return np.array(out, dtype=np.int32)


def decode_indices(idx_seq, vocab_inv: dict) -> str:
    """Inverse of encode_transcription; ignores blank (0)."""
    return ''.join(vocab_inv.get(int(i), '') for i in idx_seq if int(i) != 0)


# ---- Splits + persistence ----
def make_or_load_khatt_splits(force: bool = False) -> dict:
    """Build 90/10 from public train (deterministic stratifier — none, so just
    a simple shuffle/split with a fixed seed) and use public dev as test.

    If the user only has one bag of pairs (a single 'online-khatt_dataset'
    folder with all samples), we do an 80/10/10 fallback so that the pipeline
    still runs end-to-end.

    Caches to data_splits/khatt/.
    """
    sd = DIRS['data_splits'] / 'khatt'
    sd.mkdir(parents=True, exist_ok=True)

    cache_npz   = sd / 'features.npz'
    vocab_path  = sd / 'vocab.json'
    meta_path   = sd / 'meta.json'

    if not force and cache_npz.exists() and vocab_path.exists():
        with open(vocab_path, 'r', encoding='utf-8') as f:
            vocab = json.load(f)
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        arr = np.load(cache_npz, allow_pickle=True)
        return {
            'X_train':   arr['X_train'],   'Y_train':   arr['Y_train'],
            'X_val':     arr['X_val'],     'Y_val':     arr['Y_val'],
            'X_test':    arr['X_test'],    'Y_test':    arr['Y_test'],
            'lenX_train': arr['lenX_train'], 'lenY_train': arr['lenY_train'],
            'lenX_val':   arr['lenX_val'],   'lenY_val':   arr['lenY_val'],
            'lenX_test':  arr['lenX_test'],  'lenY_test':  arr['lenY_test'],
            'vocab':     vocab, 'vocab_inv': {int(v): k for k, v in vocab.items()},
            'meta':      meta,
        }

    print('[khatt] Loading Online-KHATT samples...')
    root = khatt_root()

    # Prefer the Molavi & BabaAli (2024) split: 90/10 split on the public
    # Training/ subdir, and Validation/ subdir is used as test.  If the
    # dataset is not in that layout, fall back to an 80/10/10 random split
    # over all parseable samples.
    tr_dir = root / 'Training'
    va_dir = root / 'Validation'
    if tr_dir.is_dir() and va_dir.is_dir():
        print('[khatt] Layout: Training/ + Validation/ detected '
              '— using Molavi 2024 split (90/10 of Training + Validation as test)')
        # parse each subset
        old_root = os.environ.get('KHATT_ROOT')
        os.environ['KHATT_ROOT'] = str(tr_dir)
        samples_train = load_khatt()
        os.environ['KHATT_ROOT'] = str(va_dir)
        samples_test  = load_khatt()
        if old_root is not None:
            os.environ['KHATT_ROOT'] = old_root
        else:
            del os.environ['KHATT_ROOT']
        samples = samples_train + samples_test
        vocab = build_vocab(samples)
        vocab_inv = {v: k for k, v in vocab.items()}
        print(f'[khatt] {len(samples_train)} train+val, {len(samples_test)} test')
        print(f'[khatt] Vocab size (incl. blank) = {len(vocab)}')
        # 90/10 split within Training/
        lengths_tr = np.array([len(s['transcription']) for s in samples_train])
        bins_tr = np.digitize(lengths_tr, [40, 80, 120])
        n_tr = len(samples_train)
        idx_tr_local, idx_val_local = train_test_split(
            np.arange(n_tr), test_size=0.1, random_state=42, stratify=bins_tr)
        idx_train = idx_tr_local
        idx_val   = idx_val_local
        idx_test  = np.arange(n_tr, n_tr + len(samples_test))  # mapped into samples
    else:
        samples = load_khatt()
        vocab = build_vocab(samples)
        vocab_inv = {v: k for k, v in vocab.items()}
        print(f'[khatt] {len(samples)} samples; Vocab size = {len(vocab)}')
        lengths = np.array([len(s['transcription']) for s in samples])
        bins = np.digitize(lengths, [40, 80, 120])
        idx_all = np.arange(len(samples))
        idx_trainval, idx_test = train_test_split(
            idx_all, test_size=0.1, random_state=42, stratify=bins)
        idx_train, idx_val = train_test_split(
            idx_trainval, test_size=1/9, random_state=42, stratify=bins[idx_trainval])
    print(f'[khatt] Train/Val/Test = {len(idx_train)}/{len(idx_val)}/{len(idx_test)}')

    # Pre-compute (4-dim) input arrays + character-index labels per sample.
    def materialize(idxs):
        Xs, Ys = [], []
        for i in idxs:
            xytp = strokes_to_xyt_pen(samples[int(i)]['strokes'])
            if len(xytp) == 0:
                continue
            # Diff x,y,t to make features translation/scale-friendlier (per paper)
            arr = xytp.copy()
            arr[1:, 0] -= xytp[:-1, 0]   # dx
            arr[1:, 1] -= xytp[:-1, 1]   # dy
            arr[1:, 2] -= xytp[:-1, 2]   # dt
            arr[0, :3]  = 0.0
            Xs.append(arr.astype(np.float32))
            y = encode_transcription(samples[int(i)]['transcription'], vocab)
            Ys.append(y)
        return Xs, Ys

    print('[khatt] Building per-sample feature arrays...')
    X_tr, Y_tr = materialize(idx_train)
    X_va, Y_va = materialize(idx_val)
    X_te, Y_te = materialize(idx_test)

    # Z-normalize each of the first 3 input channels using train statistics.
    cat = np.vstack(X_tr) if X_tr else np.zeros((1, 4), np.float32)
    means = cat[:, :3].mean(axis=0)
    stds  = cat[:, :3].std(axis=0); stds[stds < 1e-6] = 1.0
    def znorm(xs):
        for x in xs:
            x[:, :3] = (x[:, :3] - means) / stds
        return xs
    X_tr = znorm(X_tr); X_va = znorm(X_va); X_te = znorm(X_te)

    # Pad to common max_len across the dataset. We cap at 2000 (covers ~63%
    # of samples losslessly; the remaining 37% are truncated). The cap is a
    # CPU-compute compromise; the absolute upper limit observed in this dataset
    # is ~4000, but training the full length is intractable on CPU.
    max_T_env = int(os.environ.get('KHATT_MAX_T', 2000))
    max_T = int(min(np.percentile([len(x) for x in (X_tr + X_va + X_te)], 99),
                    max_T_env))
    def pad(xs):
        out = np.zeros((len(xs), max_T, 4), dtype=np.float32)
        lens = np.zeros(len(xs), dtype=np.int32)
        for i, x in enumerate(xs):
            L = min(len(x), max_T)
            out[i, :L] = x[:L]
            lens[i] = L
        return out, lens
    Xt, Lt = pad(X_tr); Xv, Lv = pad(X_va); Xs, Ls = pad(X_te)

    max_C = max((len(y) for y in (Y_tr + Y_va + Y_te)), default=1)
    def padY(ys):
        out = np.zeros((len(ys), max_C), dtype=np.int32)
        lens = np.zeros(len(ys), dtype=np.int32)
        for i, y in enumerate(ys):
            L = min(len(y), max_C)
            out[i, :L] = y[:L]
            lens[i] = L
        return out, lens
    Yt, LYt = padY(Y_tr); Yv, LYv = padY(Y_va); Yte, LYte = padY(Y_te)

    np.savez(cache_npz,
             X_train=Xt, Y_train=Yt,
             X_val=Xv,   Y_val=Yv,
             X_test=Xs,  Y_test=Yte,
             lenX_train=Lt, lenY_train=LYt,
             lenX_val=Lv,   lenY_val=LYv,
             lenX_test=Ls,  lenY_test=LYte)
    with open(vocab_path, 'w', encoding='utf-8') as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)
    meta = {'n_train': len(X_tr), 'n_val': len(X_va), 'n_test': len(X_te),
            'max_T': max_T, 'max_C': max_C, 'feature_dim': 4,
            'znorm_means': means.tolist(), 'znorm_stds': stds.tolist()}
    with open(meta_path, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f'[khatt] Cached to {sd}.  max_T={max_T}, max_C={max_C}, V={len(vocab)}')

    return {
        'X_train': Xt, 'Y_train': Yt, 'X_val': Xv, 'Y_val': Yv,
        'X_test': Xs, 'Y_test': Yte,
        'lenX_train': Lt, 'lenY_train': LYt,
        'lenX_val':   Lv, 'lenY_val':   LYv,
        'lenX_test':  Ls, 'lenY_test':  LYte,
        'vocab': vocab, 'vocab_inv': vocab_inv, 'meta': meta,
    }
