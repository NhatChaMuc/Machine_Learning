"""Tạo đặc trưng sự kiện, sản phẩm, cặp sản phẩm và phiên truy cập."""

import pandas as pd


def build_session_features(sessions: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất đặc trưng cơ bản ở cấp độ phiên."""
    raise NotImplementedError("Cài đặt trích xuất đặc trưng phiên.")


def build_item_features(events: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất đặc trưng mức độ phổ biến và tỷ lệ chuyển đổi của sản phẩm."""
    raise NotImplementedError("Cài đặt trích xuất đặc trưng sản phẩm.")


def build_pair_features(sessions: pd.DataFrame) -> pd.DataFrame:
    """Trích xuất đặc trưng cặp (session/last_item, candidate_item) cho tầng xếp hạng lại."""
    raise NotImplementedError("Cài đặt trích xuất đặc trưng cặp.")
