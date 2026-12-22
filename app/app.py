"""Cửa hàng thương mại điện tử mô phỏng Sloppee (Streamlit + HTML/CSS) cho hệ thống gợi ý theo phiên ML12."""

from pathlib import Path
import sys
import time

import joblib
import pandas as pd
import polars as pl
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.features import build_covisitation_table  # noqa: E402

FEATURES_PATH = ROOT_DIR / "data" / "processed" / "item_features_train.parquet"
TRAIN_PATH = ROOT_DIR / "data" / "processed" / "train.parquet"
MODEL_PATH = ROOT_DIR / "models" / "sloppee_ranker.joblib"
MODEL_ALGORITHM = "🤖 Two-Stage ML (Co-visitation + LightGBM)"

PRODUCT_COLUMNS = [
    "itemid",
    "pop_total",
    "pop_7d",
    "cart_rate",
    "item_categoryid",
    "item_available",
]
PRODUCT_EMOJIS = ["🎧", "⌚", "📱", "🎒", "👟", "🧴", "☕", "📷", "🎮", "💡", "🖥️", "🕶️"]
CATEGORY_ICONS = ["⚡", "🎧", "👗", "🏠", "💻", "🎒", "✨", "🎮"]
EVENT_LABELS = {"view": "👁️ Xem", "addtocart": "🛒 Thêm giỏ", "transaction": "✅ Mua"}

st.set_page_config(
    page_title="Sloppee | Sàn TMĐT Gợi ý Thông minh",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data(show_spinner=False)
def load_products() -> pd.DataFrame:
    """Đọc danh mục và đặc trưng sản phẩm từ dữ liệu huấn luyện."""
    schema_cols = set(pl.read_parquet_schema(FEATURES_PATH).keys())
    cols_to_read = [c for c in PRODUCT_COLUMNS if c in schema_cols]
    products = pd.read_parquet(FEATURES_PATH, columns=cols_to_read).copy()
    products["itemid"] = products["itemid"].astype(int)
    products["item_categoryid"] = products["item_categoryid"].fillna(-1).astype(int)
    products["pop_total"] = products["pop_total"].fillna(0).astype(int)
    products["pop_7d"] = products["pop_7d"].fillna(0).astype(int)
    products["item_available"] = products["item_available"].fillna(-1).astype(int)
    if "cart_rate" not in products.columns:
        products["cart_rate"] = 0.05
    else:
        products["cart_rate"] = products["cart_rate"].fillna(0.05).astype(float)
    return products.loc[products["item_categoryid"] >= 0].reset_index(drop=True)


@st.cache_resource(show_spinner="Đang tải mô hình gợi ý...")
def load_recommender(artifact_mtime: float | None):
    if not MODEL_PATH.exists():
        return None
    return joblib.load(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_top_categories(products: pd.DataFrame, limit: int = 7) -> list[tuple[int, int]]:
    """Trả về top danh mục kèm số lượng sản phẩm."""
    stats = (
        products.loc[products["item_categoryid"] >= 0]
        .groupby("item_categoryid")
        .agg(pop_sum=("pop_total", "sum"), item_cnt=("itemid", "count"))
        .sort_values("pop_sum", ascending=False)
        .head(limit)
    )
    return [(int(cid), int(row["item_cnt"])) for cid, row in stats.iterrows()]


@st.cache_resource(show_spinner="Đang khởi tạo bộ đồng xuất hiện từ dữ liệu phiên...")
def load_covisitation() -> dict[int, dict[int, float]]:
    """Xây bảng đồng xuất hiện có trọng số (Co-visitation) nếu có train.parquet."""
    if not TRAIN_PATH.exists():
        return {}
    train_df = pl.read_parquet(
        TRAIN_PATH, columns=["session_id", "itemid", "timestamp", "event"]
    )
    return build_covisitation_table(train_df, top_k_per_item=40)


def product_emoji(item_id: int) -> str:
    return PRODUCT_EMOJIS[item_id % len(PRODUCT_EMOJIS)]


def product_price(item_id: int) -> int:
    return 49_000 + ((item_id * 7_919) % 1_450_000 // 1_000) * 1_000


def product_discount(item_id: int) -> int:
    return [10, 15, 18, 22, 25, 30, 35, 40][item_id % 8]


def product_rating(item_id: int, cart_rate: float) -> float:
    base = 4.5 + min(0.4, cart_rate * 2.0) + ((item_id % 5) * 0.02)
    return min(5.0, round(base, 1))


def format_sold(pop_total: int) -> str:
    if pop_total >= 1000:
        return f"{pop_total / 1000:.1f}k"
    return str(pop_total)


def record_session_event(item_id: int, event_type: str = "view") -> None:
    """Ghi nhận sự kiện mới vào phiên hiện tại của khách ẩn danh."""
    events = list(st.session_state["session_events"])
    events.append({"itemid": int(item_id), "event": event_type})
    st.session_state["session_events"] = events

    history = [v for v in st.session_state["view_history"] if v != item_id]
    st.session_state["view_history"] = [int(item_id)] + history


def add_to_cart(item_id: int, qty: int = 1) -> None:
    cart = dict(st.session_state["cart"])
    cart[item_id] = cart.get(item_id, 0) + qty
    st.session_state["cart"] = cart
    record_session_event(item_id, "addtocart")
    st.session_state["cart_notice"] = f"Đã thêm Sản phẩm #{item_id} vào giỏ hàng"


def recommend_products(
    session_events: list[dict],
    catalog: pd.DataFrame,
    algorithm: str,
    covis_map: dict[int, dict[int, float]],
    top_k: int = 5,
    model=None,
) -> tuple[pd.DataFrame, float]:
    """Gợi ý sản phẩm theo thuật toán đã chọn và đo độ trễ thực thi (ms)."""
    t0 = time.perf_counter()
    # Thứ tự từ mới nhất -> cũ nhất để ưu tiên ngữ cảnh gần nhất
    seen_ordered = [e["itemid"] for e in reversed(session_events)]
    seen_set = set(seen_ordered)
    candidates = catalog.loc[~catalog["itemid"].isin(seen_set)].copy()
    event_weights = {"view": 1.0, "addtocart": 2.5, "transaction": 3.5}

    if algorithm == MODEL_ALGORITHM:
        if model is None:
            raise RuntimeError(
                "The two-stage model was selected, but no trained model is loaded. "
                "Run all cells in notebooks/03_models.ipynb first."
            )
        preds = model.recommend(list(reversed(seen_ordered)), top_k=top_k)
        if preds:
            ranked = pd.DataFrame(preds, columns=["itemid", "algo_score"]).drop_duplicates("itemid")
            ranked["itemid"] = ranked["itemid"].astype(int)
            out = ranked.merge(candidates, on="itemid", how="inner").head(top_k)
            out["reason_tag"] = out["algo_score"].map(lambda s: f"🤖 Điểm ranker: {s:.3f}")
            return out, (time.perf_counter() - t0) * 1000.0
        out = candidates.iloc[0:0].copy()
        out["algo_score"] = pd.Series(dtype=float)
        out["reason_tag"] = pd.Series(dtype=str)
        return out, (time.perf_counter() - t0) * 1000.0

    if algorithm == "Đồng xuất hiện (Co-visitation)" and seen_ordered and covis_map:
        scores: dict[int, float] = {}
        reasons: dict[int, int] = {}
        for idx, e in enumerate(reversed(session_events[-6:])):
            src_id = int(e["itemid"])
            w = event_weights.get(e["event"], 1.0) * (0.75 ** idx)
            for cand_id, c_score in covis_map.get(src_id, {}).items():
                if cand_id in seen_set:
                    continue
                add_val = c_score * w
                prev = scores.get(cand_id, 0.0)
                scores[cand_id] = prev + add_val
                if cand_id not in reasons or idx == 0:
                    reasons[cand_id] = src_id

        if scores:
            ranked = (
                pd.DataFrame(
                    [(iid, sc, reasons[iid]) for iid, sc in scores.items()],
                    columns=["itemid", "algo_score", "anchor_item"],
                )
                .sort_values("algo_score", ascending=False)
                .head(top_k * 2)
            )
            out = ranked.merge(candidates, on="itemid", how="inner").head(top_k)
            if not out.empty:
                out["reason_tag"] = out["anchor_item"].map(
                    lambda aid: f"🤝 Hay xem cùng #{aid}"
                )
                return out, (time.perf_counter() - t0) * 1000.0

    if algorithm in {"Cùng danh mục (Baseline)", "Đồng xuất hiện (Co-visitation)"} and seen_ordered:
        cat_map = catalog.set_index("itemid")["item_categoryid"].to_dict()
        last_item = seen_ordered[0]
        pref_cat = cat_map.get(last_item, -1)
        if pref_cat != -1:
            candidates["_same_cat"] = (candidates["item_categoryid"] == pref_cat).astype(int)
            out = candidates.sort_values(
                ["_same_cat", "pop_7d", "pop_total"], ascending=[False, False, False]
            ).head(top_k)
            out["algo_score"] = out["pop_7d"].astype(float)
            out["reason_tag"] = out["_same_cat"].map(
                lambda x: f"📦 Cùng danh mục {pref_cat}" if x == 1 else "🔥 Thịnh hành 7 ngày"
            )
            return out.drop(columns=["_same_cat"]), (time.perf_counter() - t0) * 1000.0

    # Fallback / Phổ biến gần đây (Recent Popularity Baseline)
    out = candidates.sort_values(["pop_7d", "pop_total"], ascending=False).head(top_k)
    out["algo_score"] = out["pop_7d"].astype(float)
    out["reason_tag"] = "🔥 Thịnh hành 7 ngày"
    return out, (time.perf_counter() - t0) * 1000.0


@st.dialog("Chi tiết sản phẩm", width="large")
def show_product_modal(item_row: pd.Series) -> None:
    """Modal xem nhanh chi tiết sản phẩm theo phong cách sàn TMĐT."""
    item_id = int(item_row["itemid"])
    cat_id = int(item_row["item_categoryid"])
    pop_total = int(item_row["pop_total"])
    pop_7d = int(item_row["pop_7d"])
    avail = int(item_row["item_available"])
    cart_rate = float(item_row.get("cart_rate", 0.05))

    sale_price = product_price(item_id)
    disc = product_discount(item_id)
    orig_price = int(round(sale_price / (1 - disc / 100) / 1000) * 1000)
    rating = product_rating(item_id, cart_rate)
    stock_badge = (
        '<span class="stock-ok">● Còn hàng giao ngay</span>'
        if avail != 0
        else '<span class="stock-low">● Tạm hết hàng</span>'
    )

    col_img, col_info = st.columns([1.05, 1.5])
    with col_img:
        st.markdown(
            f"""
            <div class="modal-art">
                <span class="badge-mall">Sloppee Mall</span>
                <span class="badge-disc">-{disc}%</span>
                <div class="modal-emoji">{product_emoji(item_id)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_info:
        st.markdown(
            f"""
            <div class="modal-title">Sản phẩm chính hãng #{item_id}</div>
            <div class="modal-rating">
                <span class="stars">★★★★★</span> <b>{rating}</b> &nbsp;|&nbsp;
                <span>{pop_total:,} lượt tương tác</span> &nbsp;|&nbsp;
                <span>{pop_7d:,} lượt trong 7 ngày</span>
            </div>
            <div class="modal-price-box">
                <span class="modal-orig">₫{orig_price:,}</span>
                <span class="modal-sale">₫{sale_price:,}</span>
                <span class="modal-tag">GIẢM {disc}%</span>
            </div>
            <div class="modal-specs">
                <div><b>Danh mục:</b> Nhóm ngành #{cat_id}</div>
                <div><b>Trạng thái kho:</b> {stock_badge}</div>
                <div><b>Tỷ lệ thêm giỏ:</b> {cart_rate * 100:.1f}%</div>
                <div><b>Vận chuyển:</b> Miễn phí vận chuyển cho đơn từ ₫150.000</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        qty = st.number_input("Số lượng", min_value=1, max_value=20, value=1, key=f"modal_qty_{item_id}")
        b1, b2 = st.columns(2)
        if b1.button("🛒 Thêm vào giỏ", key=f"modal_add_{item_id}", use_container_width=True):
            add_to_cart(item_id, int(qty))
            st.session_state["selected_item"] = None
            st.rerun()
        if b2.button("⚡ Mua ngay", key=f"modal_buy_{item_id}", type="primary", use_container_width=True):
            add_to_cart(item_id, int(qty))
            st.session_state["selected_item"] = None
            st.session_state["open_cart_modal"] = True
            st.rerun()


@st.dialog("🛒 Giỏ hàng Sloppee của bạn", width="large")
def show_cart_modal(catalog: pd.DataFrame) -> None:
    """Modal quản lý giỏ hàng và đặt hàng mô phỏng."""
    cart = dict(st.session_state["cart"])
    if not cart:
        st.info("Giỏ hàng của bạn đang trống. Hãy chọn thêm sản phẩm từ gian hàng nhé!")
        return

    cat_lookup = catalog.set_index("itemid")["item_categoryid"].to_dict()
    total_amount = 0
    total_items = 0

    for item_id, qty in list(cart.items()):
        price = product_price(item_id)
        subtotal = price * qty
        total_amount += subtotal
        total_items += qty
        c_icon, c_name, c_qty, c_sub, c_del = st.columns([0.8, 3.0, 1.5, 1.4, 0.7])
        c_icon.markdown(
            f'<div style="font-size:28px;text-align:center;background:#fff4ef;border-radius:8px;padding:4px">{product_emoji(item_id)}</div>',
            unsafe_allow_html=True,
        )
        c_name.markdown(
            f"**Sản phẩm #{item_id}**<br><span style='color:#888;font-size:12px'>Danh mục {cat_lookup.get(item_id, -1)} · ₫{price:,}</span>",
            unsafe_allow_html=True,
        )
        new_qty = c_qty.number_input(
            "SL",
            min_value=1,
            max_value=99,
            value=int(qty),
            key=f"cart_qty_input_{item_id}",
            label_visibility="collapsed",
        )
        if new_qty != qty:
            cart[item_id] = int(new_qty)
            st.session_state["cart"] = cart
            st.session_state["open_cart_modal"] = True
            st.rerun()
        c_sub.markdown(f"<div style='color:#ee4d2d;font-weight:700;padding-top:6px'>₫{subtotal:,}</div>", unsafe_allow_html=True)
        if c_del.button("✕", key=f"cart_del_{item_id}", help="Xoá khỏi giỏ"):
            cart.pop(item_id, None)
            st.session_state["cart"] = cart
            st.session_state["open_cart_modal"] = True
            st.rerun()

    st.divider()
    f1, f2 = st.columns([2, 1])
    with f1:
        st.markdown(
            f"**Tổng thanh toán ({total_items} sản phẩm):** "
            f"<span style='color:#ee4d2d;font-size:22px;font-weight:800'>₫{total_amount:,}</span>",
            unsafe_allow_html=True,
        )
    with f2:
        if st.button("✅ Đặt hàng mô phỏng", type="primary", use_container_width=True):
            for item_id in cart:
                record_session_event(item_id, "transaction")
            st.session_state["cart"] = {}
            st.session_state["open_cart_modal"] = False
            st.session_state["cart_notice"] = "🎉 Đặt hàng mô phỏng thành công! Đã ghi nhận sự kiện mua hàng vào phiên."
            st.rerun()


def render_product_card(product: pd.Series, section: str, show_reason: bool = False) -> None:
    """Render một thẻ sản phẩm kiểu sàn TMĐT với HTML/CSS + nút tương tác Streamlit."""
    item_id = int(product["itemid"])
    category_id = int(product["item_categoryid"])
    pop_total = int(product["pop_total"])
    cart_rate = float(product.get("cart_rate", 0.05))
    avail = int(product.get("item_available", 1))

    sale_price = product_price(item_id)
    disc = product_discount(item_id)
    orig_price = int(round(sale_price / (1 - disc / 100) / 1000) * 1000)
    rating = product_rating(item_id, cart_rate)
    sold_text = format_sold(pop_total)

    badge_left = (
        '<span class="card-badge-mall">Mall</span>'
        if pop_total >= 20
        else '<span class="card-badge-fav">Yêu thích</span>'
    )
    reason_html = ""
    if show_reason and "reason_tag" in product.index:
        reason_html = f'<div class="reason-pill">{product["reason_tag"]}</div>'
    stock_dot = '<span class="dot-ok">Còn hàng</span>' if avail != 0 else '<span class="dot-out">Hết hàng</span>'

    with st.container(border=True):
        st.markdown(
            f"""
            <div class="ecom-card-img">
                {badge_left}
                <span class="card-badge-disc">-{disc}%</span>
                <span class="ecom-emoji">{product_emoji(item_id)}</span>
            </div>
            <div class="ecom-title">Sản phẩm #{item_id} · Danh mục {category_id}</div>
            {reason_html}
            <div class="ecom-price-row">
                <span class="ecom-price-sale">₫{sale_price:,}</span>
                <span class="ecom-price-orig">₫{orig_price:,}</span>
            </div>
            <div class="ecom-meta-row">
                <span class="ecom-stars">★ {rating}</span>
                <span>Đã bán {sold_text} · {stock_dot}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )
        b_view, b_cart = st.columns([1.35, 1.0], gap="small")
        if b_view.button("👁️ Xem", key=f"view_{section}_{item_id}", use_container_width=True):
            record_session_event(item_id, "view")
            st.session_state["selected_item"] = item_id
            st.rerun()
        if b_cart.button("🛒 +Giỏ", key=f"cart_{section}_{item_id}", type="primary", use_container_width=True):
            add_to_cart(item_id, 1)
            st.rerun()


def inject_marketplace_css() -> None:
    """Tiêm CSS thiết kế giao diện sàn thương mại điện tử Sloppee."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --brand-orange: #ee4d2d;
            --brand-orange-dark: #d73211;
            --brand-orange-soft: #fff4ef;
            --bg-page: #f5f5f5;
            --text-main: #222222;
            --text-muted: #757575;
            --border-light: #eaeaea;
        }

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background-color: var(--bg-page);
            color: var(--text-main);
        }

        [data-testid="stHeader"] {
            background: transparent;
            height: 0.5rem;
        }

        .block-container {
            max-width: 1320px;
            padding-top: 0.5rem;
            padding-bottom: 3rem;
        }

        /* Top commerce bar */
        .top-utility-strip {
            background: linear-gradient(90deg, #e5391e 0%, #ee4d2d 50%, #ff6b35 100%);
            color: rgba(255,255,255,0.95);
            font-size: 12px;
            padding: 6px 18px;
            border-radius: 10px 10px 0 0;
            display: flex;
            justify-content: space-between;
            align-items: center;
            flex-wrap: wrap;
            gap: 8px;
        }
        .top-utility-strip b { color: #fff; }

        .nav-shell {
            background: linear-gradient(180deg, #ee4d2d 0%, #ff6433 100%);
            padding: 14px 18px 14px;
            border-radius: 0 0 12px 12px;
            box-shadow: 0 4px 14px rgba(238, 77, 45, 0.22);
            margin-bottom: 16px;
        }

        .brand-lockup {
            display: flex;
            align-items: center;
            gap: 10px;
            color: white;
        }
        .brand-icon {
            background: white;
            color: #ee4d2d;
            width: 40px;
            height: 40px;
            border-radius: 10px;
            display: grid;
            place-items: center;
            font-size: 22px;
            box-shadow: 0 3px 8px rgba(0,0,0,0.12);
        }
        .brand-name {
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.6px;
            line-height: 1.05;
            color: white;
        }
        .brand-sub {
            font-size: 10px;
            letter-spacing: 0.8px;
            text-transform: uppercase;
            opacity: 0.9;
        }

        .search-tags {
            color: rgba(255,255,255,0.92);
            font-size: 11.5px;
            margin-top: 5px;
        }
        .search-tags span {
            background: rgba(255,255,255,0.16);
            padding: 2px 8px;
            border-radius: 99px;
            margin-right: 5px;
        }

        /* Hero Banner Grid */
        .hero-main {
            background: radial-gradient(circle at 88% 22%, rgba(255,255,255,0.22), transparent 30%),
                        linear-gradient(125deg, #ee4d2d 0%, #ff7337 55%, #ff9852 100%);
            border-radius: 12px;
            padding: 24px 28px;
            color: white;
            min-height: 182px;
            position: relative;
            overflow: hidden;
            box-shadow: 0 4px 16px rgba(238, 77, 45, 0.16);
        }
        .hero-tag {
            display: inline-block;
            background: #ffeb3b;
            color: #b71c1c;
            font-size: 11px;
            font-weight: 800;
            padding: 3px 10px;
            border-radius: 4px;
            text-transform: uppercase;
            margin-bottom: 10px;
        }
        .hero-main h1 {
            color: white;
            font-size: 27px;
            font-weight: 800;
            margin: 0 0 8px;
            line-height: 1.2;
        }
        .hero-main p {
            margin: 0;
            font-size: 14px;
            max-width: 540px;
            opacity: 0.95;
        }
        .hero-badges {
            display: flex;
            gap: 8px;
            flex-wrap: wrap;
            margin-top: 14px;
        }
        .hero-badge-pill {
            background: rgba(255,255,255,0.2);
            border: 1px solid rgba(255,255,255,0.4);
            border-radius: 99px;
            padding: 4px 11px;
            font-size: 11.5px;
            font-weight: 600;
        }
        .hero-art {
            position: absolute;
            right: 26px;
            bottom: 12px;
            font-size: 86px;
            filter: drop-shadow(0 12px 16px rgba(100,20,0,0.25));
            user-select: none;
        }

        .side-promo-card {
            background: white;
            border: 1px solid var(--border-light);
            border-radius: 10px;
            padding: 12px 15px;
            margin-bottom: 10px;
            box-shadow: 0 2px 6px rgba(0,0,0,0.03);
        }
        .side-promo-title {
            font-size: 13px;
            font-weight: 700;
            color: #222;
            margin-bottom: 4px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }
        .latency-pill {
            background: #e8f7ed;
            color: #157a43;
            font-size: 11px;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 99px;
        }
        .session-chip {
            display: inline-block;
            background: #fff3ec;
            color: #b53d18;
            border: 1px solid #ffd5c2;
            border-radius: 6px;
            padding: 2px 7px;
            font-size: 11px;
            font-weight: 600;
            margin: 2px 3px 2px 0;
        }

        /* Section headers */
        .section-bar {
            background: white;
            border-radius: 10px;
            padding: 12px 16px;
            border-left: 4px solid var(--brand-orange);
            display: flex;
            justify-content: space-between;
            align-items: center;
            margin: 18px 0 12px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.04);
        }
        .section-bar-title {
            font-size: 17px;
            font-weight: 800;
            color: #ee4d2d;
            text-transform: uppercase;
            letter-spacing: 0.2px;
        }
        .section-bar-sub {
            font-size: 12.5px;
            color: #666;
        }

        /* Product Cards */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: white;
            border: 1px solid #ececec !important;
            border-radius: 10px !important;
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
        }
        [data-testid="stVerticalBlockBorderWrapper"]:hover {
            transform: translateY(-3px);
            border-color: #ee4d2d !important;
            box-shadow: 0 8px 20px rgba(238, 77, 45, 0.12);
        }

        .ecom-card-img {
            height: 136px;
            background: linear-gradient(145deg, #fff6f2 0%, #ffe6db 100%);
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
            margin-bottom: 8px;
        }
        .ecom-emoji { font-size: 62px; }
        .card-badge-mall {
            position: absolute;
            top: 7px;
            left: 7px;
            background: #d0011b;
            color: white;
            font-size: 10px;
            font-weight: 700;
            padding: 2px 6px;
            border-radius: 3px;
        }
        .card-badge-fav {
            position: absolute;
            top: 7px;
            left: 7px;
            background: #ee4d2d;
            color: white;
            font-size: 10px;
            font-weight: 700;
            padding: 2px 6px;
            border-radius: 3px;
        }
        .card-badge-disc {
            position: absolute;
            top: 0;
            right: 8px;
            background: #ffd839;
            color: #d0011b;
            font-size: 11px;
            font-weight: 800;
            padding: 3px 6px 5px;
            border-radius: 0 0 4px 4px;
        }
        .ecom-title {
            font-size: 13.5px;
            font-weight: 600;
            color: #222;
            line-height: 1.3;
            min-height: 36px;
            margin-bottom: 4px;
        }
        .reason-pill {
            display: inline-block;
            background: #eef6ff;
            color: #1659b5;
            border: 1px solid #cfe2ff;
            font-size: 10.5px;
            font-weight: 600;
            border-radius: 4px;
            padding: 2px 6px;
            margin-bottom: 5px;
            max-width: 100%;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        .ecom-price-row {
            display: flex;
            align-items: baseline;
            gap: 6px;
            margin: 3px 0;
        }
        .ecom-price-sale {
            color: #ee4d2d;
            font-size: 17px;
            font-weight: 800;
        }
        .ecom-price-orig {
            color: #9e9e9e;
            font-size: 11.5px;
            text-decoration: line-through;
        }
        .ecom-meta-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            font-size: 11px;
            color: #757575;
            margin-bottom: 6px;
        }
        .ecom-stars { color: #ffad27; font-weight: 700; }
        .dot-ok { color: #16794a; font-weight: 600; }
        .dot-out { color: #b91c1c; font-weight: 600; }

        /* Modal Quick View */
        .modal-art {
            background: linear-gradient(145deg, #fff4ef, #ffe1d4);
            border-radius: 12px;
            min-height: 230px;
            display: flex;
            align-items: center;
            justify-content: center;
            position: relative;
        }
        .modal-emoji { font-size: 105px; }
        .badge-mall {
            position: absolute; top: 12px; left: 12px;
            background: #d0011b; color: white; font-size: 11px; font-weight: 700;
            padding: 3px 8px; border-radius: 4px;
        }
        .badge-disc {
            position: absolute; top: 12px; right: 12px;
            background: #ffd839; color: #d0011b; font-size: 12px; font-weight: 800;
            padding: 3px 8px; border-radius: 4px;
        }
        .modal-title { font-size: 20px; font-weight: 800; color: #222; margin-bottom: 6px; }
        .modal-rating { font-size: 13px; color: #666; margin-bottom: 12px; }
        .modal-rating .stars { color: #ffad27; }
        .modal-price-box {
            background: #fafafa;
            border-radius: 8px;
            padding: 12px 14px;
            margin-bottom: 12px;
            display: flex;
            align-items: center;
            gap: 10px;
        }
        .modal-orig { color: #999; text-decoration: line-through; font-size: 14px; }
        .modal-sale { color: #ee4d2d; font-size: 26px; font-weight: 800; }
        .modal-tag {
            background: #ee4d2d; color: white; font-size: 11px; font-weight: 700;
            padding: 2px 7px; border-radius: 4px;
        }
        .modal-specs { font-size: 13px; color: #444; line-height: 1.7; margin-bottom: 10px; }
        .stock-ok { color: #157a43; font-weight: 700; }
        .stock-low { color: #b91c1c; font-weight: 700; }

        /* Buttons & Inputs */
        div[data-testid="stButton"] > button {
            border-radius: 7px;
            font-size: 12.5px;
            font-weight: 600;
            border-color: #ee4d2d;
            color: #ee4d2d;
            background: white;
            padding: 0.35rem 0.6rem;
        }
        div[data-testid="stButton"] > button:hover {
            background: #fff3ef;
            border-color: #d73211;
            color: #d73211;
        }
        div[data-testid="stButton"] > button[kind="primary"] {
            background: #ee4d2d;
            border-color: #ee4d2d;
            color: white;
        }
        div[data-testid="stButton"] > button[kind="primary"]:hover {
            background: #d73211;
            border-color: #d73211;
            color: white;
        }
        [data-testid="stTextInput"] input {
            background: white;
            border: 2px solid #ffffff;
            border-radius: 8px;
            color: #222;
        }
        .ecom-footer {
            margin-top: 32px;
            background: white;
            border-top: 3px solid #ee4d2d;
            border-radius: 10px;
            padding: 18px 22px;
            color: #666;
            font-size: 12.5px;
            display: flex;
            justify-content: space-between;
            flex-wrap: wrap;
            gap: 10px;
        }
        @media (max-width: 760px) {
            .hero-art { display: none; }
            .hero-main h1 { font-size: 21px; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_session_state() -> None:
    defaults = {
        "view_history": [],
        "session_events": [],
        "cart": {},
        "cart_notice": None,
        "selected_item": None,
        "active_category": None,
        "open_cart_modal": False,
        "catalog_limit": 20,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def main() -> None:
    if not FEATURES_PATH.exists():
        st.error(
            "Chưa tìm thấy dữ liệu sản phẩm. Hãy chạy `notebooks/02_features.ipynb` để tạo "
            "`data/processed/item_features_train.parquet` trước."
        )
        st.stop()

    init_session_state()
    inject_marketplace_css()

    products = load_products()
    model_mtime = MODEL_PATH.stat().st_mtime if MODEL_PATH.exists() else None
    recommender = load_recommender(model_mtime)
    covis_map = load_covisitation()
    top_categories = get_top_categories(products, limit=7)

    if st.session_state["cart_notice"]:
        st.toast(st.session_state["cart_notice"])
        st.session_state["cart_notice"] = None

    cart_count = sum(st.session_state["cart"].values())
    session_events = st.session_state["session_events"]

    # 1. Top Utility Bar & Marketplace Header
    st.markdown(
        f"""
        <div class="top-utility-strip">
            <div>Kênh Người Bán &nbsp;|&nbsp; Trở thành Đối tác Sloppee &nbsp;|&nbsp; Demo Hệ thống Gợi ý ML12 (Retailrocket)</div>
            <div>Phiên ẩn danh hiện tại: <b>{len(session_events)} sự kiện</b> &nbsp;|&nbsp; Kho sản phẩm: <b>{len(products):,} mặt hàng</b></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown('<div class="nav-shell">', unsafe_allow_html=True)
        nav_logo, nav_search, nav_cart = st.columns([2.0, 6.2, 1.8], vertical_alignment="center")
        with nav_logo:
            st.markdown(
                """
                <div class="brand-lockup">
                    <div class="brand-icon">🛍️</div>
                    <div>
                        <div class="brand-name">SLOPPEE</div>
                        <div class="brand-sub">Sàn TMĐT · Session AI</div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with nav_search:
            search_term = st.text_input(
                "Tìm kiếm sản phẩm",
                placeholder="🔍 Tìm sản phẩm trên Sloppee theo mã #itemid hoặc mã danh mục...",
                label_visibility="collapsed",
            )
            tag_preview = " ".join(f"<span>#{cid}</span>" for cid, _ in top_categories[:5])
            st.markdown(
                f'<div class="search-tags">Gợi ý danh mục hot: {tag_preview}</div>',
                unsafe_allow_html=True,
            )
        with nav_cart:
            if st.button(f"🛒 Giỏ hàng ({cart_count})", key="open_cart_btn", use_container_width=True):
                st.session_state["open_cart_modal"] = True
        st.markdown("</div>", unsafe_allow_html=True)

    # 2. Hero Banner + Side Session & Algorithm Inspector
    algo_options = []
    if recommender is not None:
        algo_options.append(MODEL_ALGORITHM)
    if covis_map:
        algo_options.append("Đồng xuất hiện (Co-visitation)")
    algo_options.extend(["Cùng danh mục (Baseline)", "Phổ biến 7 ngày (Baseline)"])

    hero_col, side_col = st.columns([2.15, 1.0], gap="medium")
    with hero_col:
        st.markdown(
            """
            <div class="hero-main">
                <div class="hero-tag">⚡ FLASH PERSONALIZATION · ML12</div>
                <h1>Mua sắm thông minh cho khách ẩn danh</h1>
                <p>Không cần đăng nhập — chỉ cần xem hoặc thêm vào giỏ, Sloppee cập nhật danh sách gợi ý phù hợp nhất ngay lập tức.</p>
                <div class="hero-badges">
                    <span class="hero-badge-pill">🎯 Phản hồi thời gian thực &lt; 300ms</span>
                    <span class="hero-badge-pill">🤝 Đồng xuất hiện theo phiên</span>
                    <span class="hero-badge-pill">🛡️ Freeship đơn từ ₫150K</span>
                </div>
                <div class="hero-art">🛒</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with side_col:
        if session_events:
            recent_pills = "".join(
                f'<span class="session-chip">{EVENT_LABELS.get(e["event"], e["event"])} #{e["itemid"]}</span>'
                for e in session_events[-5:]
            )
        else:
            recent_pills = '<span style="color:#888;font-size:12px">Chưa có tương tác. Hãy bấm <b>Xem</b> một sản phẩm bất kỳ!</span>'

        st.markdown(
            f"""
            <div class="side-promo-card">
                <div class="side-promo-title">
                    <span>👣 Chuỗi hành vi phiên ({len(session_events)})</span>
                </div>
                <div>{recent_pills}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        c_algo, c_reset = st.columns([2.2, 1.0])
        selected_algo = c_algo.selectbox(
            "Thuật toán gợi ý",
            options=algo_options,
            label_visibility="collapsed",
        )
        if recommender is None:
            c_algo.info(
                "Chưa có model đã huấn luyện. Chạy toàn bộ notebook "
                "`notebooks/03_models.ipynb` để bật gợi ý Co-visitation + LightGBM."
            )
        elif selected_algo == MODEL_ALGORITHM:
            c_algo.caption(
                f"✅ Model LightGBM đã nạp · Top-{recommender.candidate_count} ứng viên · "
                "Điểm ranker là thứ hạng tương đối, không phải xác suất."
            )
        if c_reset.button("🔄 Phiên mới", use_container_width=True):
            st.session_state["view_history"] = []
            st.session_state["session_events"] = []
            st.session_state["selected_item"] = None
            st.rerun()

    # 3. Horizontal Category Strip
    st.markdown(
        """
        <div class="section-bar">
            <div class="section-bar-title">🏷️ Danh mục nổi bật</div>
            <div class="section-bar-sub">Lọc nhanh ngành hàng theo mức độ phổ biến</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    cat_entries: list[tuple[int | None, str]] = [(None, "🏠 Tất cả")] + [
        (cid, f"{CATEGORY_ICONS[(idx + 1) % len(CATEGORY_ICONS)]} DM {cid} ({cnt:,})")
        for idx, (cid, cnt) in enumerate(top_categories)
    ]
    cat_cols = st.columns(len(cat_entries))
    for col, (cid, label) in zip(cat_cols, cat_entries):
        is_active = st.session_state["active_category"] == cid
        if col.button(
            label,
            key=f"cat_btn_{cid}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_category"] = cid
            st.session_state["catalog_limit"] = 20
            st.rerun()

    # 4. Recommendation Section (Live Latency + Optional Parallel Comparison)
    t_ctrl1, t_ctrl2, t_ctrl3 = st.columns([2.4, 1.2, 1.4], vertical_alignment="center")
    with t_ctrl1:
        top_k_choice = st.segmented_control(
            "Số lượng gợi ý",
            options=[5, 10, 20],
            default=5,
            format_func=lambda x: f"Top {x}",
            label_visibility="collapsed",
        )
        top_k_val = int(top_k_choice or 5)
    with t_ctrl2:
        compare_mode = st.toggle("⚖️ So sánh song song", value=False)
    with t_ctrl3:
        compare_algo = (
            st.selectbox(
                "Đối chiếu với",
                options=[a for a in algo_options if a != selected_algo] or algo_options,
                label_visibility="collapsed",
            )
            if compare_mode
            else None
        )

    recs_primary, latency_ms = recommend_products(
        session_events=session_events,
        catalog=products,
        algorithm=selected_algo,
        covis_map=covis_map,
        top_k=top_k_val,
        model=recommender,
    )
    latency_badge = f"⚡ {latency_ms:.1f} ms (< 300ms)" if latency_ms < 300 else f"⏱️ {latency_ms:.1f} ms"
    st.markdown(
        f"""
        <div class="section-bar">
            <div class="section-bar-title">✨ Gợi ý hôm nay cho bạn · {selected_algo}</div>
            <div class="section-bar-sub"><span class="latency-pill">{latency_badge}</span> &nbsp; Cập nhật theo thời gian thực</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if selected_algo == MODEL_ALGORITHM and recs_primary.empty:
        st.warning(
            "Model chưa trả về sản phẩm khớp catalog cho phiên này. "
            "Thử xem thêm sản phẩm để tạo ngữ cảnh gợi ý."
        )

    if compare_mode and compare_algo:
        recs_secondary, lat2_ms = recommend_products(
            session_events=session_events,
            catalog=products,
            algorithm=compare_algo,
            covis_map=covis_map,
            top_k=min(5, top_k_val),
            model=recommender,
        )
        col_left, col_right = st.columns(2, gap="large")
        with col_left:
            st.caption(f"**{selected_algo}** — ⚡ {latency_ms:.1f} ms")
            for idx, (_, row) in enumerate(recs_primary.head(5).iterrows()):
                render_product_card(row, f"cmp_a_{idx}", show_reason=True)
        with col_right:
            st.caption(f"**{compare_algo}** — ⚡ {lat2_ms:.1f} ms")
            for idx, (_, row) in enumerate(recs_secondary.head(5).iterrows()):
                render_product_card(row, f"cmp_b_{idx}", show_reason=True)
    else:
        for row_start in range(0, len(recs_primary), 5):
            cols = st.columns(5, gap="small")
            for col, (_, product) in zip(cols, recs_primary.iloc[row_start : row_start + 5].iterrows()):
                with col:
                    render_product_card(product, f"rec_{row_start}", show_reason=True)

    # 5. Main Marketplace Catalog Grid + Sorting
    filtered = products
    if st.session_state["active_category"] is not None:
        filtered = filtered.loc[filtered["item_categoryid"] == st.session_state["active_category"]]
    if search_term.strip():
        q = search_term.strip().lstrip("#")
        mask = (
            filtered["itemid"].astype(str).str.contains(q, regex=False)
            | filtered["item_categoryid"].astype(str).str.contains(q, regex=False)
        )
        filtered = filtered.loc[mask]

    sort_col1, sort_col2 = st.columns([3.5, 1.5], vertical_alignment="center")
    with sort_col1:
        st.markdown(
            f"""
            <div class="section-bar" style="margin-top:12px">
                <div class="section-bar-title">🛒 Khám phá gian hàng</div>
                <div class="section-bar-sub">Tìm thấy <b>{len(filtered):,}</b> sản phẩm phù hợp</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with sort_col2:
        sort_by = st.selectbox(
            "Sắp xếp",
            ["Bán chạy 7 ngày", "Phổ biến nhất", "Giá: Thấp đến Cao", "Giá: Cao đến Thấp"],
            label_visibility="collapsed",
        )

    if filtered.empty:
        st.info("Không tìm thấy sản phẩm phù hợp. Hãy thử từ khóa hoặc danh mục khác.")
    else:
        sorted_df = filtered.copy()
        if sort_by == "Bán chạy 7 ngày":
            sorted_df = sorted_df.sort_values(["pop_7d", "pop_total"], ascending=False)
        elif sort_by == "Phổ biến nhất":
            sorted_df = sorted_df.sort_values(["pop_total", "pop_7d"], ascending=False)
        elif sort_by == "Giá: Thấp đến Cao":
            sorted_df["_p"] = sorted_df["itemid"].map(product_price)
            sorted_df = sorted_df.sort_values("_p", ascending=True)
        else:
            sorted_df["_p"] = sorted_df["itemid"].map(product_price)
            sorted_df = sorted_df.sort_values("_p", ascending=False)

        limit = int(st.session_state["catalog_limit"])
        page_df = sorted_df.head(limit)
        for row_start in range(0, len(page_df), 5):
            cols = st.columns(5, gap="small")
            for col, (_, product) in zip(cols, page_df.iloc[row_start : row_start + 5].iterrows()):
                with col:
                    render_product_card(product, f"cat_{row_start}", show_reason=False)

        if len(sorted_df) > limit:
            _, btn_mid, _ = st.columns([2, 1.5, 2])
            if btn_mid.button(f"Xem thêm sản phẩm ({limit}/{len(sorted_df):,})", use_container_width=True):
                st.session_state["catalog_limit"] = limit + 20
                st.rerun()

    # 6. Interactive Quick-View & Cart Dialogs
    if st.session_state["selected_item"] is not None:
        sel = products.loc[products["itemid"] == st.session_state["selected_item"]]
        st.session_state["selected_item"] = None
        if not sel.empty:
            show_product_modal(sel.iloc[0])

    if st.session_state["open_cart_modal"]:
        st.session_state["open_cart_modal"] = False
        show_cart_modal(products)

    # 7. Footer
    st.markdown(
        """
        <div class="ecom-footer">
            <div><b>SLOPPEE MARKETPLACE</b> · Hệ thống gợi ý sản phẩm theo phiên (ML12)</div>
            <div>Dữ liệu hành vi thực: Retailrocket Dataset · Giá, đánh giá &amp; tên hiển thị được minh họa từ <code>itemid</code>.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
