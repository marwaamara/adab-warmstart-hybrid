"""Deterministic seed control + environment capture."""
from __future__ import annotations

import json
import os
import platform
import random
import sys

import numpy as np


def set_global_seed(seed: int) -> None:
    """Seed every RNG we use. TF deterministic ops are best-effort on CPU."""
    os.environ['PYTHONHASHSEED'] = str(seed)
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
        tf.keras.utils.set_random_seed(seed)
        try:
            tf.config.experimental.enable_op_determinism()
        except Exception:
            pass
    except ImportError:
        pass


def capture_env(out_path: str) -> dict:
    """Write a JSON of versions + platform + GPU info to out_path."""
    info: dict = {
        'python_version': sys.version,
        'platform':       platform.platform(),
        'processor':      platform.processor(),
    }
    for pkg in ('tensorflow', 'numpy', 'pandas', 'sklearn',
                'matplotlib', 'seaborn'):
        try:
            mod = __import__(pkg)
            info[pkg] = getattr(mod, '__version__', 'unknown')
        except ImportError:
            info[pkg] = 'not installed'
    try:
        import tensorflow as tf
        gpus = tf.config.list_physical_devices('GPU')
        info['gpus'] = [g.name for g in gpus] if gpus else []
        info['tf_built_with_cuda'] = tf.test.is_built_with_cuda()
    except Exception as e:
        info['gpus'] = f'error: {e}'
    with open(out_path, 'w', encoding='utf-8') as f:
        json.dump(info, f, indent=2)
    return info
