"""Hybrid ranking utilities."""
from __future__ import annotations
import math
import numpy as np

def minmax(values):
    values = np.asarray(values, dtype=float)
    if len(values) == 0:
        return values
    lo, hi = np.min(values), np.max(values)
    if hi - lo < 1e-12:
        return np.zeros_like(values)
    return (values - lo) / (hi - lo)

def hybrid_scores(dense_scores, bm25_scores, pagerank_scores, lambda_dense=0.5,
                  lambda_bm25=0.3, lambda_pr=0.2):
    """Normalize query-local scores; log PageRank with epsilon to avoid log(0)."""
    dense = minmax(dense_scores)
    lexical = minmax(bm25_scores)
    pr = np.log(np.maximum(np.asarray(pagerank_scores, dtype=float), 1e-15))
    pr = minmax(pr)
    weights = np.array([lambda_dense, lambda_bm25, lambda_pr], dtype=float)
    if np.any(weights < 0) or weights.sum() <= 0:
        raise ValueError("Les poids doivent être positifs et leur somme non nulle.")
    weights /= weights.sum()
    return weights[0]*dense + weights[1]*lexical + weights[2]*pr
