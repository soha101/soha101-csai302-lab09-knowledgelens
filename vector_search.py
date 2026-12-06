"""Cosine similarity and exact k-NN (brute force) with NumPy (Section 3.2)."""
from __future__ import annotations

import numpy as np


def normalize(v: np.ndarray) -> np.ndarray:
    """Return v scaled to unit length (rows if 2-D). Zero vectors stay zero."""
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 0)


def cosine_similarity(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine of the query against every row of `matrix` (does not assume unit norm)."""
    q = np.asarray(query, dtype=np.float64).ravel()
    m = np.asarray(matrix, dtype=np.float64)
    if m.ndim == 1:
        m = m[None, :]
    qn = np.linalg.norm(q)
    mn = np.linalg.norm(m, axis=1)
    denom = qn * mn
    dots = m @ q
    return np.divide(dots, denom, out=np.zeros_like(dots), where=denom > 0)


def knn_exact(query: np.ndarray, matrix: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Compare the query with every stored vector; return the best k (index, score).

    Sorted by descending score, ties broken by the lower index. Indices are distinct.
    """
    if k <= 0:
        return []
    scores = cosine_similarity(query, matrix)
    order = np.lexsort((np.arange(len(scores)), -scores))[:k]
    return [(int(i), float(scores[i])) for i in order]
