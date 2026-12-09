"""Khung đánh giá Recall@K, MRR@K, NDCG@K và Coverage theo trình tự thời gian."""

from typing import Sequence
import math


def recall_at_k(recommended: Sequence[int], ground_truth: Sequence[int], k: int = 20) -> float:
    """Tính Recall@K cho một phiên."""
    if not ground_truth:
        return 0.0
    hits = len(set(recommended[:k]) & set(ground_truth))
    return hits / len(set(ground_truth))


def mrr_at_k(recommended: Sequence[int], ground_truth: Sequence[int], k: int = 20) -> float:
    """Tính Mean Reciprocal Rank @K cho một phiên."""
    truth = set(ground_truth)
    for rank, item in enumerate(recommended[:k], start=1):
        if item in truth:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(recommended: Sequence[int], ground_truth: Sequence[int], k: int = 20) -> float:
    """Tính NDCG@K cho một phiên (nhị phân)."""
    truth = set(ground_truth)
    if not truth:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank, item in enumerate(recommended[:k], start=1) if item in truth)
    ideal_hits = min(len(truth), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0
