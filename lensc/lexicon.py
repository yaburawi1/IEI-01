"""Lexical utilities: normalization, tokenization, TF-IDF cosine matching.

Deliberately dependency-light (stdlib only). No neural network components:
matching methods are (a) exact/substring lexical matching and (b) TF-IDF
cosine similarity over bag-of-words vectors. These are the "lexical" and
"lightweight distributional" tiers used in E1.
"""
from __future__ import annotations

import math
import re
from collections import Counter

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in",
    "into", "is", "it", "of", "on", "or", "that", "the", "their", "this",
    "to", "with", "will", "which", "includes", "including", "such", "also",
}

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def normalize(text: str) -> str:
    """Lowercase, strip punctuation, replace separators, collapse whitespace."""
    t = text.replace("_", " ").replace("-", " ").lower()
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(normalize(text)) if t not in STOPWORDS]


def content_fingerprint(text: str) -> str:
    """Stable fingerprint used for evidence de-duplication."""
    return " ".join(tokenize(text))


class TfIdfIndex:
    """Minimal TF-IDF cosine index for course name+description matching."""

    def __init__(self, docs: dict[str, str]):
        """docs: id -> text (name + description concatenated)."""
        self.ids = list(docs)
        self.doc_tf = {i: Counter(tokenize(t)) for i, t in docs.items()}
        df = Counter()
        for tf in self.doc_tf.values():
            df.update(set(tf))
        self.n_docs = len(docs)
        self.idf = {
            term: math.log((1 + self.n_docs) / (1 + c)) + 1
            for term, c in df.items()
        }

    def _vec(self, tf: Counter) -> dict[str, float]:
        return {t: (1 + math.log(c)) * self.idf.get(t, math.log(1 + self.n_docs) + 1)
                for t, c in tf.items()}

    @staticmethod
    def _cos(u: dict[str, float], v: dict[str, float]) -> float:
        num = sum(w * v.get(t, 0.0) for t, w in u.items())
        nu = math.sqrt(sum(w * w for w in u.values()))
        nv = math.sqrt(sum(w * w for w in v.values()))
        return num / (nu * nv) if nu and nv else 0.0

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        q = self._vec(Counter(tokenize(query)))
        scored = [(i, self._cos(q, self._vec(self.doc_tf[i]))) for i in self.ids]
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


def lexical_match(query: str, name: str) -> str:
    """Return match class: 'exact' | 'contained' | 'none' (normalized strings)."""
    q, n = normalize(query), normalize(name)
    if q == n:
        return "exact"
    if q and n and (q in n or n in q):
        return "contained"
    return "none"
