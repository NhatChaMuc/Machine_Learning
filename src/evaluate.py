"""Khung đánh giá Recall@K, MRR@K, NDCG@K và Catalog Coverage@K dùng chung cho mọi mô hình."""

from typing import Iterable, Mapping, Sequence
import math


def recall_at_k(recommended: Sequence[int], ground_truth: Sequence[int], k: int = 20) -> float:
    """Tính Recall@K cho một phiên."""
    if not ground_truth:
        return 0.0
    truth = set(ground_truth)
    hits = len(set(recommended[:k]) & truth)
    return hits / len(truth)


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
    dcg = sum(
        1.0 / math.log2(rank + 1)
        for rank, item in enumerate(recommended[:k], start=1)
        if item in truth
    )
    ideal_hits = min(len(truth), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage_at_k(
    recommendations: Iterable[Sequence[int]],
    catalog_items: set[int] | frozenset[int],
    k: int = 20,
) -> float:
    """Tỷ lệ sản phẩm khác nhau được gợi ý trên tổng số sản phẩm trong danh mục."""
    if not catalog_items:
        return 0.0
    recommended_items: set[int] = set()
    for recs in recommendations:
        recommended_items.update(recs[:k])
    return len(recommended_items & catalog_items) / len(catalog_items)


def evaluate_session_recommendations(
    predictions: Mapping[int, Sequence[int]],
    ground_truths: Mapping[int, Sequence[int]],
    catalog_items: set[int] | frozenset[int] | None = None,
    k: int = 20,
) -> dict[str, float]:
    """Đánh giá tập hợp các phiên theo Recall@K, MRR@K, NDCG@K và Coverage@K."""
    n = len(ground_truths)
    if n == 0:
        return {f"Recall@{k}": 0.0, f"MRR@{k}": 0.0, f"NDCG@{k}": 0.0, f"Coverage@{k}": 0.0}

    recalls, mrrs, ndcgs = [], [], []
    all_recs = []
    for sid, truth in ground_truths.items():
        recs = predictions.get(sid, ())
        all_recs.append(recs)
        recalls.append(recall_at_k(recs, truth, k=k))
        mrrs.append(mrr_at_k(recs, truth, k=k))
        ndcgs.append(ndcg_at_k(recs, truth, k=k))

    results = {
        f"Recall@{k}": sum(recalls) / n,
        f"MRR@{k}": sum(mrrs) / n,
        f"NDCG@{k}": sum(ndcgs) / n,
    }
    if catalog_items is not None:
        results[f"Coverage@{k}"] = catalog_coverage_at_k(all_recs, catalog_items, k=k)
    return results
