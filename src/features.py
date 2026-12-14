"""Tạo đặc trưng sự kiện, sản phẩm, phiên truy cập và cặp (phiên, ứng viên) tối ưu bằng Polars.

Thiết kế tuân thủ nguyên tắc không rò rỉ dữ liệu theo thời gian:
- Đặc trưng sản phẩm (pop_7d, cart_rate, tuổi sản phẩm) chỉ tính từ lịch sử trước `cutoff_ts`.
- Đặc trưng phiên chỉ tính trên tiền tố phiên (prefix), tách biệt hoàn toàn với sản phẩm đích cuối phiên.
"""

from pathlib import Path
from typing import Any, Mapping
import math
import polars as pl


DEFAULT_EVENT_WEIGHTS: dict[str, float] = {
    "view": 1.0,
    "addtocart": 3.0,
    "transaction": 5.0,
}


def load_category_parents(raw_dir: str | Path = "data/raw") -> dict[int, int]:
    """Đọc category_tree.csv trả về ánh xạ categoryid -> parentid (-1 nếu là nút gốc)."""
    df = pl.read_csv(Path(raw_dir) / "category_tree.csv")
    return {
        int(row[0]): (-1 if row[1] is None else int(row[1]))
        for row in df.iter_rows()
    }


def add_event_weights(
    events_df: pl.DataFrame,
    weights: Mapping[str, float] = DEFAULT_EVENT_WEIGHTS,
    decay_alpha: float = 0.3,
) -> pl.DataFrame:
    """Thêm trọng số theo loại hành vi và trọng số suy giảm theo vị trí trong phiên."""
    df = events_df.sort(["session_id", "timestamp"])
    return (
        df.with_columns([
            pl.col("event")
            .replace_strict(dict(weights), default=1.0)
            .cast(pl.Float32)
            .alias("event_weight"),
            pl.col("itemid").cum_count().over("session_id").alias("pos_in_session"),
            pl.len().over("session_id").alias("session_total_len"),
        ])
        .with_columns(
            (
                (-decay_alpha * (pl.col("session_total_len") - pl.col("pos_in_session"))).exp()
            )
            .cast(pl.Float32)
            .alias("recency_weight")
        )
        .with_columns(
            (pl.col("event_weight") * pl.col("recency_weight"))
            .cast(pl.Float32)
            .alias("combined_event_weight")
        )
    )


def split_session_prefix_target(
    sessions_df: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Tách mỗi phiên (>= 2 sự kiện) thành tiền tố đầu vào (prefix) và sự kiện đích cuối phiên."""
    df = (
        sessions_df.sort(["session_id", "timestamp"])
        .with_columns([
            pl.col("itemid").cum_count().over("session_id").alias("_step"),
            pl.len().over("session_id").alias("_len"),
        ])
    )
    prefix_df = df.filter(pl.col("_step") < pl.col("_len")).drop(["_step", "_len"])
    target_df = (
        df.filter(pl.col("_step") == pl.col("_len"))
        .select([
            "session_id",
            "visitorid",
            "session_start",
            pl.col("itemid").alias("target_item"),
            pl.col("event").alias("target_event"),
            pl.col("categoryid").alias("target_category"),
            pl.col("timestamp").alias("target_timestamp"),
        ])
    )
    return prefix_df, target_df


def build_item_features(
    history_events: pl.DataFrame,
    cutoff_ts: int | None = None,
    smoothing_views: float = 20.0,
) -> pl.DataFrame:
    """Trích xuất đặc trưng sản phẩm chỉ dùng dữ liệu lịch sử trước `cutoff_ts`."""
    ms_per_day = 24 * 60 * 60 * 1000
    df = history_events
    if cutoff_ts is None:
        cutoff_ts = int(df["timestamp"].max())
    else:
        df = df.filter(pl.col("timestamp") < cutoff_ts)

    cutoff_7d = cutoff_ts - 7 * ms_per_day

    item_stats = (
        df.sort(["itemid", "timestamp"])
        .group_by("itemid")
        .agg([
            pl.len().cast(pl.Int32).alias("pop_total"),
            (pl.col("timestamp") >= cutoff_7d).sum().cast(pl.Int32).alias("pop_7d"),
            (pl.col("event") == "view").sum().cast(pl.Int32).alias("view_cnt"),
            (pl.col("event") == "addtocart").sum().cast(pl.Int32).alias("cart_cnt"),
            (pl.col("event") == "transaction").sum().cast(pl.Int32).alias("tx_cnt"),
            (
                ((pl.col("event") == "view") & (pl.col("timestamp") >= cutoff_7d))
                .sum()
                .cast(pl.Int32)
                .alias("view_cnt_7d")
            ),
            (
                ((pl.col("event") == "addtocart") & (pl.col("timestamp") >= cutoff_7d))
                .sum()
                .cast(pl.Int32)
                .alias("cart_cnt_7d")
            ),
            pl.col("timestamp").min().alias("_first_ts"),
            pl.col("categoryid").last().cast(pl.Int32).alias("item_categoryid"),
            pl.col("available").last().cast(pl.Int8).alias("item_available"),
        ])
        .with_columns([
            ((pl.col("cart_cnt") + 1.0) / (pl.col("view_cnt") + smoothing_views))
            .cast(pl.Float32)
            .alias("cart_rate"),
            ((pl.col("tx_cnt") + 0.5) / (pl.col("view_cnt") + smoothing_views))
            .cast(pl.Float32)
            .alias("tx_rate"),
            ((cutoff_ts - pl.col("_first_ts")) / ms_per_day)
            .clip(lower_bound=0.0)
            .cast(pl.Float32)
            .alias("item_age_days"),
            (pl.col("pop_7d") + 1).log().cast(pl.Float32).alias("log_pop_7d"),
        ])
        .drop("_first_ts")
    )
    return item_stats


def build_session_features(prefix_events: pl.DataFrame) -> pl.DataFrame:
    """Trích xuất đặc trưng ở cấp độ tiền tố phiên (không chứa sự kiện đích)."""
    df = add_event_weights(prefix_events)
    return (
        df.sort(["session_id", "timestamp"])
        .group_by("session_id")
        .agg([
            pl.len().cast(pl.Int16).alias("session_len"),
            pl.col("itemid").n_unique().cast(pl.Int16).alias("session_unique_items"),
            (
                pl.col("categoryid")
                .filter(pl.col("categoryid") != -1)
                .n_unique()
                .cast(pl.Int16)
                .alias("session_unique_cats")
            ),
            (pl.col("event") == "addtocart").any().cast(pl.Int8).alias("session_has_cart"),
            (pl.col("event") == "transaction").any().cast(pl.Int8).alias("session_has_tx"),
            (
                ((pl.col("timestamp").max() - pl.col("timestamp").min()) / 1000.0)
                .cast(pl.Float32)
                .alias("session_duration_sec")
            ),
            pl.col("event_weight").sum().cast(pl.Float32).alias("session_weight_sum"),
            pl.col("itemid").last().cast(pl.Int32).alias("last_item"),
            pl.col("categoryid").last().cast(pl.Int32).alias("last_category"),
            pl.col("event").last().alias("last_event"),
            pl.col("itemid").alias("prefix_items"),
            pl.col("categoryid").alias("prefix_categories"),
            pl.col("combined_event_weight").alias("prefix_weights"),
        ])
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


def build_pair_features(
    candidates_df: pl.DataFrame,
    session_features_df: pl.DataFrame,
    item_features_df: pl.DataFrame,
    covis_map: Mapping[int, Mapping[int, float]] | None = None,
    category_parents: Mapping[int, int] | None = None,
    item2vec_model: Any | None = None,
) -> pl.DataFrame:
    """Tạo bảng đặc trưng cặp (session_id, itemid) cho tầng xếp hạng lại (LightGBM).

    Parameters
    ----------
    candidates_df:
        DataFrame chứa tối thiểu 2 cột: `session_id`, `itemid` (và tùy chọn `label`).
    session_features_df:
        Output của `build_session_features`.
    item_features_df:
        Output của `build_item_features`.
    """
    joined = (
        candidates_df.join(session_features_df, on="session_id", how="left")
        .join(item_features_df, on="itemid", how="left")
        .with_columns([
            pl.col("pop_total").fill_null(0),
            pl.col("pop_7d").fill_null(0),
            pl.col("log_pop_7d").fill_null(0.0),
            pl.col("cart_rate").fill_null(0.0),
            pl.col("tx_rate").fill_null(0.0),
            pl.col("item_age_days").fill_null(0.0),
            pl.col("item_categoryid").fill_null(-1),
            pl.col("item_available").fill_null(-1),
        ])
    )

    covis_last_list: list[float] = []
    covis_sum_list: list[float] = []
    same_cat_last_list: list[int] = []
    in_sess_cats_list: list[int] = []
    already_in_sess_list: list[int] = []
    same_parent_cat_list: list[int] = []
    i2v_sim_list: list[float] = []

    wv = getattr(item2vec_model, "wv", item2vec_model) if item2vec_model is not None else None

    rows = joined.select([
        "itemid",
        "last_item",
        "last_category",
        "item_categoryid",
        "prefix_items",
        "prefix_categories",
        "prefix_weights",
    ]).iter_rows()

    for cand, last_item, last_cat, cand_cat, p_items, p_cats, p_weights in rows:
        # 1. Co-visitation với sản phẩm cuối & toàn bộ tiền tố
        c_last = 0.0
        c_sum = 0.0
        if covis_map is not None and p_items is not None:
            if last_item is not None:
                c_last = covis_map.get(last_item, {}).get(cand, 0.0)
            for p_it, p_w in zip(p_items, p_weights):
                score = covis_map.get(p_it, {}).get(cand, 0.0)
                if score > 0.0:
                    c_sum += score * float(p_w)
        covis_last_list.append(c_last)
        covis_sum_list.append(c_sum)

        # 2. Danh mục & xuất hiện trong phiên
        same_cat = 1 if (cand_cat != -1 and last_cat != -1 and cand_cat == last_cat) else 0
        same_cat_last_list.append(same_cat)

        in_cats = 1 if (cand_cat != -1 and p_cats is not None and cand_cat in p_cats) else 0
        in_sess_cats_list.append(in_cats)

        already = 1 if (p_items is not None and cand in p_items) else 0
        already_in_sess_list.append(already)

        if category_parents is not None and cand_cat != -1 and last_cat != -1:
            p_cand = category_parents.get(cand_cat, -1)
            p_last = category_parents.get(last_cat, -1)
            same_parent = 1 if (p_cand != -1 and p_cand == p_last) else 0
        else:
            same_parent = 0
        same_parent_cat_list.append(same_parent)

        # 3. Item2Vec cosine similarity với last_item (nếu có)
        sim = 0.0
        if wv is not None and last_item is not None:
            k_cand, k_last = str(cand), str(last_item)
            if k_cand in wv and k_last in wv:
                sim = float(wv.similarity(k_cand, k_last))
                if math.isnan(sim):
                    sim = 0.0
        i2v_sim_list.append(sim)

    return (
        joined.drop(["prefix_items", "prefix_categories", "prefix_weights"])
        .with_columns([
            pl.Series("covis_score_last", covis_last_list, dtype=pl.Float32),
            pl.Series("covis_score_sum", covis_sum_list, dtype=pl.Float32),
            pl.Series("same_category_last", same_cat_last_list, dtype=pl.Int8),
            pl.Series("in_session_cats", in_sess_cats_list, dtype=pl.Int8),
            pl.Series("already_in_session", already_in_sess_list, dtype=pl.Int8),
            pl.Series("same_parent_category", same_parent_cat_list, dtype=pl.Int8),
            pl.Series("item2vec_sim_last", i2v_sim_list, dtype=pl.Float32),
        ])
    )
