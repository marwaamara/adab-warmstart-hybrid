"""Extract penultimate-layer activations and project to 2D (t-SNE / PCA)."""
from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.decomposition import PCA


def extract_penultimate(model: tf.keras.Model, X: np.ndarray) -> np.ndarray:
    """Return outputs of the layer named 'penultimate', or pre-classifier GAP."""
    layer_name = None
    for name in ('penultimate', 'gap_tx', 'gap'):
        try:
            model.get_layer(name)
            layer_name = name
            break
        except ValueError:
            continue
    if layer_name is None:
        raise RuntimeError('No penultimate/gap layer found in model.')
    feat_model = tf.keras.Model(model.input, model.get_layer(layer_name).output)
    return feat_model.predict(X, verbose=0)


def project_pca(feats: np.ndarray, n_components: int = 2) -> np.ndarray:
    return PCA(n_components=n_components, random_state=0).fit_transform(feats)


def project_tsne(feats: np.ndarray, perplexity: int = 30,
                 n_iter: int = 1000) -> np.ndarray:
    # Lazy import — t-SNE pulls in extra deps.
    from sklearn.manifold import TSNE
    n = feats.shape[0]
    perp = max(5, min(perplexity, max(5, (n - 1) // 3)))
    return TSNE(n_components=2, perplexity=perp, n_iter=n_iter,
                init='pca', random_state=0).fit_transform(feats)
