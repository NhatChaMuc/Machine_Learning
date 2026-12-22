"""Hàm dùng chung cho ứng dụng demo Sloppee (tạo bảng đồng xuất hiện theo phiên)."""

from typing import Mapping
import polars as pl


DEFAULT_EVENT_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 5.0,
}


def add_event_weights(
    events_df: pl.DataFrame,
    weights: Mapping[str, float] = DEFAULT_EVENT_WEIGHTS,
) -> pl.DataFrame:
    """Gán trọng số sự kiện theo loại hành vi."""
    return events_df.with_columns(
        pl.col("event")
        .replace_strict(dict(weights), default=1.0)
        .cast(pl.Float32)
        .alias("event_weight")
    )


def build_covisitation_table(
    history_events: pl.DataFrame,
    top_k_per_item: int = 100,
) -> dict[int, dict[int, float]]:
    """Xây bảng đồng xuất hiện có trọng số giữa các cặp sản phẩm trong lịch sử phiên."""
    weighted = add_event_weights(history_events).select(
        ["session_id", "itemid", "timestamp", "event_weight"]
    )
    pairs = (
        weighted.join(weighted, on="session_id", suffix="_cand")
        .filter(pl.col("itemid") != pl.col("itemid_cand"))
        .with_columns(
            (
                pl.col("event_weight_cand")
                * pl.when(pl.col("timestamp_cand") > pl.col("timestamp")).then(1.5).otherwise(0.8)
            )
            .cast(pl.Float32)
            .alias("pair_w")
        )
        .group_by(["itemid", "itemid_cand"])
        .agg(pl.col("pair_w").sum().alias("covis_score"))
        .sort(["itemid", "covis_score"], descending=[False, True])
        .with_columns(pl.col("itemid_cand").cum_count().over("itemid").alias("rnk"))
        .filter(pl.col("rnk") <= top_k_per_item)
        .drop("rnk")
    )

    covis_map: dict[int, dict[int, float]] = {}
    for src, dst, score in pairs.iter_rows():
        bucket = covis_map.get(src)
        if bucket is None:
            covis_map[src] = {dst: float(score)}
        else:
            bucket[dst] = float(score)
    return covis_map
