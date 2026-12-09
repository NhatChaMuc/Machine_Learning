"""Mô hình gợi ý hai tầng: Tầng 1 (Truy xuất ứng viên) và Tầng 2 (Xếp hạng lại)."""

from typing import Sequence


class CandidateRetriever:
    """Tầng 1: Truy xuất ứng viên (Covisitation / ItemKNN / Item2Vec)."""

    def fit(self, sessions):
        raise NotImplementedError("Cài đặt huấn luyện tầng truy xuất.")

    def retrieve(self, session_items: Sequence[int], top_k: int = 100) -> list[int]:
        raise NotImplementedError("Cài đặt truy xuất ứng viên.")


class TwoStageRecommender:
    """Tầng 2: Xếp hạng lại (LightGBM) trên tập ứng viên từ Tầng 1."""

    def fit(self, X, y):
        raise NotImplementedError("Cài đặt huấn luyện tầng xếp hạng lại.")

    def recommend(self, session_items: Sequence[int], top_k: int = 20) -> list[tuple[int, float]]:
        raise NotImplementedError("Cài đặt dự đoán Top-K gợi ý.")
