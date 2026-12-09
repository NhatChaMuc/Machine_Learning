"""Tiền xử lý dữ liệu: đọc dữ liệu tối ưu RAM, lọc bot, cắt phiên (>30 phút), gán thuộc tính theo thời điểm."""

from pathlib import Path
import pandas as pd


def load_events(raw_dir: str | Path = "data/raw") -> pd.DataFrame:
    """Đọc bảng events.csv với kiểu dữ liệu tối ưu bộ nhớ."""
    path = Path(raw_dir) / "events.csv"
    dtypes = {
        "visitorid": "int32",
        "event": "category",
        "itemid": "int32",
        "transactionid": "float32",
    }
    df = pd.read_csv(path, dtype=dtypes)
    df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    return df.sort_values(["visitorid", "timestamp"]).reset_index(drop=True)


def filter_bots(events: pd.DataFrame, max_events_per_visitor: int = 500) -> pd.DataFrame:
    """Loại bỏ các visitor có hành vi bất thường (nghi ngờ bot)."""
    counts = events["visitorid"].value_counts()
    valid_visitors = counts[counts <= max_events_per_visitor].index
    return events[events["visitorid"].isin(valid_visitors)].copy()


def build_sessions(events: pd.DataFrame, gap_minutes: int = 30) -> pd.DataFrame:
    """Cắt chuỗi sự kiện của mỗi visitor thành các phiên dựa trên khoảng nghỉ > gap_minutes."""
    df = events.sort_values(["visitorid", "timestamp"]).copy()
    time_diff = df.groupby("visitorid")["timestamp"].diff()
    new_session = time_diff.isna() | (time_diff > pd.Timedelta(minutes=gap_minutes))
    df["session_id"] = new_session.cumsum().astype("int32")
    return df
