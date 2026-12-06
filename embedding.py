"""TF-IDF embedding model (scikit-learn). Chunks and queries use the same model."""
from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer

from chunking import Chunk

# question filler words that carry no topic information
_STOP = set(ENGLISH_STOP_WORDS) | {"does", "did", "doe", "use", "used", "using", "explain", "tell", "describe"}
_TOKEN = re.compile(r"[a-z][a-z0-9]+")


def _stem(tok: str) -> str:
    """Very light plural stripping so 'phases' matches 'phase'."""
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def analyze(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class TfidfEmbedder:
    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(analyzer=analyze, sublinear_tf=True, norm="l2")

    @staticmethod
    def chunk_text(chunk: Chunk) -> str:
        # the heading is part of the embedded text so section titles help retrieval
        return f"{chunk.heading}\n{chunk.text}" if chunk.heading else chunk.text

    def fit_transform(self, chunks: list[Chunk]) -> np.ndarray:
        matrix = self.vectorizer.fit_transform([self.chunk_text(c) for c in chunks])
        return np.asarray(matrix.todense(), dtype=np.float64)

    def embed(self, text: str) -> np.ndarray:
        """Unit-length query vector; all zeros if no query word is in the vocabulary."""
        vec = self.vectorizer.transform([text])
        return np.asarray(vec.todense(), dtype=np.float64).ravel()

    def terms(self, text: str) -> list[str]:
        """Content terms of a text as the model sees them (stop words removed)."""
        return analyze(text)
