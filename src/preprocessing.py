"""Tiện ích đọc dữ liệu gốc tối ưu RAM."""

from pathlib import Path
import polars as pl


def load_raw_events(raw_dir: str | Path = "data/raw") -> pl.DataFrame:
    """Đọc events.csv với kiểu dữ liệu tối ưu bộ nhớ và bỏ trùng hoàn toàn."""
    return (
        pl.read_csv(
            Path(raw_dir) / "events.csv",
            schema_overrides={
                "timestamp": pl.Int64,
                "visitorid": pl.Int32,
                "event": pl.String,
                "itemid": pl.Int32,
                "transactionid": pl.Float64,
            },
        )
        .unique()
        .sort(["visitorid", "timestamp"])
    )
