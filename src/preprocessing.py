"""Tiền xử lý dữ liệu Retailrocket tối ưu RAM bằng Polars:
- Bỏ dòng trùng hoàn toàn.
- Loại bot theo ngưỡng số sự kiện / visitor.
- Cắt phiên khi khoảng nghỉ > 30 phút.
- Gộp lượt xem (`view`) trùng sản phẩm liên tiếp trong cùng phiên.
- Lọc phiên có ít nhất 2 sự kiện.
- Chia tập train / val / test theo thời gian bắt đầu phiên (14 ngày cuối cho test, 14 ngày trước đó cho val).
- Gán thuộc tính sản phẩm (`categoryid`, `available`) theo giá trị gần nhất trước thời điểm phiên (không rò rỉ tương lai).
"""

from pathlib import Path
import polars as pl


def load_events_pl(raw_dir: str | Path = "data/raw") -> pl.DataFrame:
    """Đọc events.csv với kiểu dữ liệu tối ưu và loại bỏ các dòng trùng hoàn toàn."""
    path = Path(raw_dir) / "events.csv"
    df = pl.read_csv(
        path,
        schema_overrides={
            "timestamp": pl.Int64,
            "visitorid": pl.Int32,
            "event": pl.String,
            "itemid": pl.Int32,
            "transactionid": pl.Float64,
        },
    )
    return df.unique().sort(["visitorid", "timestamp"])


def filter_bots_pl(events: pl.DataFrame, max_events_per_visitor: int = 500) -> pl.DataFrame:
    """Loại bỏ các visitor có số sự kiện vượt ngưỡng (nghi ngờ bot/crawler)."""
    valid_visitors = (
        events.group_by("visitorid")
        .len()
        .filter(pl.col("len") <= max_events_per_visitor)
        .select("visitorid")
    )
    return events.join(valid_visitors, on="visitorid", how="inner")


def build_sessions_pl(events: pl.DataFrame, gap_minutes: int = 30) -> pl.DataFrame:
    """Cắt chuỗi sự kiện của mỗi visitor thành các phiên dựa trên khoảng nghỉ > gap_minutes."""
    gap_ms = gap_minutes * 60 * 1000
    df = events.sort(["visitorid", "timestamp"])
    return df.with_columns(
        (
            pl.col("timestamp").diff().over("visitorid").is_null()
            | (pl.col("timestamp").diff().over("visitorid") > gap_ms)
        )
        .cum_sum()
        .cast(pl.Int32)
        .alias("session_id")
    )


def merge_consecutive_views_pl(sessions_df: pl.DataFrame) -> pl.DataFrame:
    """Gộp các lượt xem (`view`) trùng sản phẩm liên tiếp trong cùng một phiên."""
    df = sessions_df.sort(["session_id", "timestamp"])
    prev_item = pl.col("itemid").shift(1).over("session_id")
    prev_event = pl.col("event").shift(1).over("session_id")
    is_dup_view = (
        (pl.col("event") == "view")
        & (prev_event == "view")
        & (pl.col("itemid") == prev_item)
    )
    return df.filter(~is_dup_view.fill_null(False))


def filter_short_sessions_pl(sessions_df: pl.DataFrame, min_events: int = 2) -> pl.DataFrame:
    """Chỉ giữ lại các phiên có ít nhất `min_events` sự kiện."""
    valid_sessions = (
        sessions_df.group_by("session_id")
        .len()
        .filter(pl.col("len") >= min_events)
        .select("session_id")
    )
    return sessions_df.join(valid_sessions, on="session_id", how="inner")


def split_sessions_by_time_pl(
    sessions_df: pl.DataFrame,
    val_days: int = 14,
    test_days: int = 14,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, dict]:
    """Chia train / val / test theo thời gian bắt đầu phiên (session_start)."""
    ms_per_day = 24 * 60 * 60 * 1000
    session_starts = sessions_df.group_by("session_id").agg(
        pl.col("timestamp").min().alias("session_start")
    )
    max_ts = session_starts["session_start"].max()
    test_cutoff = max_ts - test_days * ms_per_day
    val_cutoff = test_cutoff - val_days * ms_per_day

    df = sessions_df.join(session_starts, on="session_id", how="left")
    train_df = df.filter(pl.col("session_start") < val_cutoff)
    val_df = df.filter((pl.col("session_start") >= val_cutoff) & (pl.col("session_start") < test_cutoff))
    test_df = df.filter(pl.col("session_start") >= test_cutoff)

    meta = {
        "max_ts": int(max_ts),
        "val_cutoff": int(val_cutoff),
        "test_cutoff": int(test_cutoff),
    }
    return train_df, val_df, test_df, meta


def load_item_properties_pl(raw_dir: str | Path = "data/raw") -> tuple[pl.DataFrame, pl.DataFrame]:
    """Đọc item_properties_part1/2.csv tối ưu RAM, chỉ giữ `categoryid` và `available`."""
    raw_path = Path(raw_dir)
    parts = []
    for fname in ["item_properties_part1.csv", "item_properties_part2.csv"]:
        lf = (
            pl.scan_csv(raw_path / fname)
            .filter(pl.col("property").is_in(["categoryid", "available"]))
            .select(["timestamp", "itemid", "property", "value"])
        )
        parts.append(lf.collect())

    props = pl.concat(parts)
    cat_df = (
        props.filter(pl.col("property") == "categoryid")
        .select([
            pl.col("timestamp").cast(pl.Int64),
            pl.col("itemid").cast(pl.Int32),
            pl.col("value").cast(pl.Int32, strict=False).fill_null(-1).alias("categoryid"),
        ])
        .sort(["itemid", "timestamp"])
    )
    avail_df = (
        props.filter(pl.col("property") == "available")
        .select([
            pl.col("timestamp").cast(pl.Int64),
            pl.col("itemid").cast(pl.Int32),
            pl.col("value").cast(pl.Int8, strict=False).fill_null(-1).alias("available"),
        ])
        .sort(["itemid", "timestamp"])
    )
    return cat_df, avail_df


def attach_item_properties_pl(
    sessions_df: pl.DataFrame,
    cat_df: pl.DataFrame,
    avail_df: pl.DataFrame,
) -> pl.DataFrame:
    """Gán `categoryid` và `available` gần nhất trước `session_start` (thiếu -> -1)."""
    df = sessions_df.sort(["itemid", "session_start"])
    df = df.join_asof(
        cat_df.rename({"timestamp": "session_start"}),
        on="session_start",
        by="itemid",
        strategy="backward",
    )
    df = df.join_asof(
        avail_df.rename({"timestamp": "session_start"}),
        on="session_start",
        by="itemid",
        strategy="backward",
    )
    return df.with_columns([
        pl.col("categoryid").fill_null(-1).cast(pl.Int32),
        pl.col("available").fill_null(-1).cast(pl.Int8),
    ]).sort(["session_id", "timestamp"])


def run_preprocessing_pipeline(
    raw_dir: str | Path = "data/raw",
    processed_dir: str | Path = "data/processed",
    max_events_per_visitor: int = 500,
    gap_minutes: int = 30,
    min_session_events: int = 2,
    val_days: int = 14,
    test_days: int = 14,
) -> dict:
    """Chạy toàn bộ pipeline tiền xử lý và lưu train/val/test ra Parquet."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    events = load_events_pl(raw_dir)
    n_dedup = events.height

    events_no_bot = filter_bots_pl(events, max_events_per_visitor=max_events_per_visitor)
    n_after_bot = events_no_bot.height

    sessions = build_sessions_pl(events_no_bot, gap_minutes=gap_minutes)
    sessions_merged = merge_consecutive_views_pl(sessions)
    n_after_merge = sessions_merged.height

    sessions_filtered = filter_short_sessions_pl(sessions_merged, min_events=min_session_events)
    n_sessions = sessions_filtered["session_id"].n_unique()

    train_df, val_df, test_df, meta = split_sessions_by_time_pl(
        sessions_filtered, val_days=val_days, test_days=test_days
    )

    cat_df, avail_df = load_item_properties_pl(raw_dir)
    train_df = attach_item_properties_pl(train_df, cat_df, avail_df)
    val_df = attach_item_properties_pl(val_df, cat_df, avail_df)
    test_df = attach_item_properties_pl(test_df, cat_df, avail_df)

    train_df.write_parquet(out_dir / "train.parquet")
    val_df.write_parquet(out_dir / "val.parquet")
    test_df.write_parquet(out_dir / "test.parquet")

    return {
        "events_dedup": n_dedup,
        "events_after_bot_filter": n_after_bot,
        "events_after_merge_views": n_after_merge,
        "events_final": sessions_filtered.height,
        "total_sessions_ge2": n_sessions,
        "train_events": train_df.height,
        "train_sessions": train_df["session_id"].n_unique(),
        "val_events": val_df.height,
        "val_sessions": val_df["session_id"].n_unique(),
        "test_events": test_df.height,
        "test_sessions": test_df["session_id"].n_unique(),
        **meta,
    }
