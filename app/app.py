"""Cửa hàng demo Streamlit với gợi ý sản phẩm theo phiên."""

from pathlib import Path

import pandas as pd
import streamlit as st


ROOT_DIR = Path(__file__).resolve().parents[1]
FEATURES_PATH = ROOT_DIR / "data" / "processed" / "item_features_train.parquet"
PRODUCT_COLUMNS = [
    "itemid",
    "pop_total",
    "pop_7d",
    "item_categoryid",
    "item_available",
]
PRODUCT_EMOJIS = ["🎧", "⌚", "📱", "🎒", "👟", "🧴", "☕", "📷", "🎮", "💡"]
RECOMMENDATION_LIMIT = 5
recommender = None

st.set_page_config(
    page_title="Sloppee | Mua sắm theo gu của bạn",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="collapsed",
)


@st.cache_data
def load_products() -> pd.DataFrame:
    """Đọc đặc trưng sản phẩm đã được tạo từ dữ liệu huấn luyện."""
    products = pd.read_parquet(FEATURES_PATH, columns=PRODUCT_COLUMNS)
    products = products.copy()
    products["itemid"] = products["itemid"].astype(int)
    products["item_categoryid"] = products["item_categoryid"].fillna(-1).astype(int)
    products["pop_total"] = products["pop_total"].fillna(0).astype(int)
    products["pop_7d"] = products["pop_7d"].fillna(0).astype(int)
    products["item_available"] = products["item_available"].fillna(-1).astype(int)
    return products.loc[products["item_categoryid"] >= 0].copy()


def add_to_history(item_id: int) -> None:
    history = st.session_state["view_history"]
    st.session_state["view_history"] = [item_id] + [
        viewed_id for viewed_id in history if viewed_id != item_id
    ]


def product_emoji(item_id: int) -> str:
    return PRODUCT_EMOJIS[item_id % len(PRODUCT_EMOJIS)]


def product_price(item_id: int) -> int:
    return 39_000 + (item_id * 7_919 % 1_460_000)


def recommend_products(
    session_items: list[int],
    catalog: pd.DataFrame,
    model=None,
) -> pd.DataFrame:
    """Chuẩn hoá kết quả model hoặc dùng baseline cho bản demo hiện tại."""
    candidates = catalog.loc[~catalog["itemid"].isin(session_items)].copy()

    if model is not None:
        predictions = model.recommend(session_items, top_k=RECOMMENDATION_LIMIT)
        if not predictions:
            return candidates.iloc[0:0].copy()
        ranked_items = pd.DataFrame(predictions, columns=["itemid", "model_score"])
        ranked_items["itemid"] = ranked_items["itemid"].astype(int)
        ranked_items = ranked_items.drop_duplicates("itemid")
        return (
            ranked_items.merge(candidates, on="itemid", how="inner")
            .head(RECOMMENDATION_LIMIT)
            .assign(recommendation_source="model")
        )

    if session_items:
        category_by_item = catalog.set_index("itemid")["item_categoryid"]
        recent_category = category_by_item.reindex(session_items).dropna()
        if not recent_category.empty:
            preferred_category = int(recent_category.iloc[0])
            candidates["_same_category"] = (
                candidates["item_categoryid"] == preferred_category
            ).astype(int)
            candidates = candidates.sort_values(
                ["_same_category", "pop_7d", "pop_total"],
                ascending=[False, False, False],
            )
            candidates = candidates.assign(
                recommendation_source=f"category_{preferred_category}"
            )
        else:
            candidates = candidates.sort_values(
                ["pop_7d", "pop_total"], ascending=False
            ).assign(recommendation_source="popularity")
    else:
        candidates = candidates.sort_values(
            ["pop_7d", "pop_total"], ascending=False
        ).assign(recommendation_source="popularity")
    return candidates.head(RECOMMENDATION_LIMIT)


def render_product_card(product: pd.Series, section: str) -> None:
    item_id = int(product["itemid"])
    category_id = int(product["item_categoryid"])
    popularity = int(product["pop_total"])
    price = product_price(item_id)

    with st.container(border=True):
        art_label = "GỢI Ý CHO BẠN" if section == "recommendation" else "SLOPPEE"
        score_badge = ""
        if "model_score" in product.index:
            score_badge = f'<div class="model-score">ĐIỂM MODEL · {float(product["model_score"]):.3f}</div>'
        st.markdown(
            f"""
            <div class="product-art">
                <span class="product-emoji">{product_emoji(item_id)}</span>
                <span class="art-label">{art_label}</span>
            </div>
            <div class="product-name">Sản phẩm #{item_id}</div>
            <div class="product-price">₫{price:,.0f}</div>
            <div class="product-meta">Danh mục {category_id} · {popularity:,} lượt tương tác</div>
            {score_badge}
            """,
            unsafe_allow_html=True,
        )
        if st.button("🛍️ Xem sản phẩm", key=f"view_{section}_{item_id}", use_container_width=True):
            add_to_history(item_id)
            st.session_state["selected_item"] = item_id
            st.rerun()
        if st.button("🛒 Thêm vào giỏ", key=f"cart_{section}_{item_id}", use_container_width=True):
            cart = dict(st.session_state["cart"])
            cart[item_id] = cart.get(item_id, 0) + 1
            st.session_state["cart"] = cart
            st.session_state["cart_notice"] = f"Đã thêm sản phẩm #{item_id} vào giỏ hàng"
            st.rerun()


@st.cache_data
def get_categories(products: pd.DataFrame) -> list[int]:
    popular_categories = (
        products.loc[products["item_categoryid"] >= 0]
        .groupby("item_categoryid")["pop_total"]
        .sum()
        .sort_values(ascending=False)
    )
    return [int(category_id) for category_id in popular_categories.index[:7]]


if not FEATURES_PATH.exists():
    st.error(
        "Chưa tìm thấy dữ liệu sản phẩm. Hãy chạy notebook tạo "
        "`data/processed/item_features_train.parquet` trước."
    )
    st.stop()

products = load_products()
if "view_history" not in st.session_state:
    st.session_state["view_history"] = []
if "cart" not in st.session_state:
    st.session_state["cart"] = {}
if "cart_notice" not in st.session_state:
    st.session_state["cart_notice"] = None
if "selected_item" not in st.session_state:
    st.session_state["selected_item"] = None
if "active_category" not in st.session_state:
    st.session_state["active_category"] = None

cart_count = sum(st.session_state["cart"].values())
if st.session_state["cart_notice"]:
    st.toast(st.session_state["cart_notice"])
    st.session_state["cart_notice"] = None
st.markdown(
    """
    <style>
    :root { --market-orange: #ee4d2d; }
    .stApp { background: #f5f5f5; }
    [data-testid="stHeader"] { background: #f5f5f5; }
    .block-container { max-width: 1440px; padding-top: 1.2rem; }
    .market-logo { font-size: 30px; font-weight: 850; white-space: nowrap; letter-spacing: -.8px; }
    .market-logo-mark { color: #ee4d2d; }
    .cart-summary { color: #ee4d2d; font-size: 16px; font-weight: 750; white-space: nowrap; }
    .hero {
        background:
            radial-gradient(circle at 88% 30%, rgba(255,255,255,.2), transparent 22%),
            linear-gradient(120deg, #ef4b2e, #ff8b45);
        color: white; border-radius: 12px; padding: 26px 34px;
        min-height: 160px; margin: 8px 0 18px; position: relative; overflow: hidden;
    }
    .hero h2 { color: white; font-size: 30px; margin: 0 0 8px; }
    .hero p { margin: 0; font-size: 15px; }
    .hero-pill {
        display: inline-block; background: rgba(255,255,255,.2);
        border: 1px solid rgba(255,255,255,.5); border-radius: 20px;
        padding: 5px 12px; margin-top: 14px; font-size: 12px;
    }
    .hero-aside {
        position: absolute; right: 7%; top: 24px; font-size: 88px;
        filter: drop-shadow(0 10px 12px rgba(120,40,20,.2));
    }
    .section-heading {
        font-size: 20px; font-weight: 750; color: #333;
        border-bottom: 2px solid #ee4d2d; padding-bottom: 10px;
        margin: 22px 0 16px;
    }
    .product-art {
        height: 145px; background: linear-gradient(145deg, #fff1eb, #ffe1d2);
        border-radius: 8px; display: flex; align-items: center;
        justify-content: center; position: relative; margin-bottom: 10px;
    }
    .product-emoji { font-size: 68px; }
    .art-label {
        position: absolute; left: 8px; top: 8px; color: #ee4d2d;
        background: white; border-radius: 3px; padding: 3px 6px;
        font-size: 9px; font-weight: 700;
    }
    .product-name { font-size: 14px; color: #333; min-height: 22px; }
    .product-price { color: #ee4d2d; font-size: 20px; margin: 5px 0; }
    .product-meta { color: #888; font-size: 11px; min-height: 18px; }
    .model-score {
        color: #16794a; background: #e8f7ed; display: inline-block;
        font-size: 10px; font-weight: 750; border-radius: 4px;
        padding: 4px 7px; margin-top: 6px;
    }
    .model-status {
        color: #76500c; background: #fff7df; border: 1px solid #f3dfaa;
        border-radius: 7px; padding: 9px 12px; font-size: 12px; margin: 10px 0;
    }
    .session-strip {
        color: #91451f; background: #fff3ec; border-left: 4px solid #ee4d2d;
        border-radius: 6px; padding: 11px 14px; font-size: 13px; margin: 12px 0;
    }
    .empty-state {
        color: #777; background: white; border: 1px dashed #e2c7ba;
        border-radius: 9px; padding: 18px; text-align: center;
    }
    .detail-card {
        background: white; border: 1px solid #f0d7ca; border-radius: 12px;
        padding: 18px 22px; margin: 14px 0;
    }
    .detail-art {
        min-height: 115px; display: grid; place-items: center;
        background: linear-gradient(145deg, #fff1eb, #ffe1d2);
        border-radius: 10px; font-size: 64px;
    }
    @media (max-width: 760px) {
        .hero { padding: 22px; }
        .hero h2 { font-size: 24px; }
        .hero-aside { right: 12px; top: 66px; font-size: 44px; opacity: .7; }
    }
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: white; border-color: #eee; border-radius: 9px;
    }
    div[data-testid="stButton"] > button {
        background: white; border-color: #ee4d2d; color: #ee4d2d; font-size: 13px;
    }
    div[data-testid="stButton"] > button[kind="primary"] {
        background: #ee4d2d; color: white; border-color: #ee4d2d;
    }
    div[data-testid="stButton"] > button:hover {
        background: #fff3ef; border-color: #ee4d2d; color: #ee4d2d;
    }
    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: #d94327; color: white; border-color: #d94327;
    }
    [data-testid="stTextInput"] input {
        background: white; color: #333; border: 1px solid #ee4d2d;
    }
    .notice { color: #777; font-size: 12px; margin: 4px 0 12px; }
    </style>
    """,
    unsafe_allow_html=True,
)

logo_col, search_col, cart_col = st.columns([1.7, 6, 1.5])
with logo_col:
    st.markdown(
        '<div class="market-logo"><span class="market-logo-mark">🛍️ SLOPPEE</span>'
        '<small style="display:block;color:#777;font-size:10px;font-weight:500;'
        'letter-spacing:1px">MUA SẮM THEO GU</small></div>',
        unsafe_allow_html=True,
    )
with search_col:
    search_term = st.text_input(
        "Tìm kiếm sản phẩm",
        placeholder="Tìm sản phẩm theo mã hoặc danh mục...",
        label_visibility="collapsed",
    )
with cart_col:
    st.markdown(
        f'<div class="cart-summary">🛒 Giỏ hàng ({cart_count})</div>',
        unsafe_allow_html=True,
    )

st.markdown(
    """
    <div class="hero">
        <h2>Chạm đúng gu, chọn đúng món</h2>
        <p>Khám phá sản phẩm nổi bật và tìm thêm lựa chọn hợp với phiên mua sắm của bạn.</p>
        <span class="hero-pill">✨ Mỗi lượt xem giúp Sloppee hiểu gu hơn</span>
        <span class="hero-aside">🛍️</span>
    </div>
    """,
    unsafe_allow_html=True,
)

categories = get_categories(products)
st.markdown('<div class="section-heading">Danh mục nổi bật</div>', unsafe_allow_html=True)
category_options: list[int | None] = [None] + categories
category_columns = st.columns(len(category_options))
for column, category_id in zip(category_columns, category_options):
    label = "🏠 Tất cả" if category_id is None else f"📦 {category_id}"
    if column.button(
        label,
        key=f"category_{category_id}",
        type="primary" if st.session_state["active_category"] == category_id else "secondary",
        use_container_width=True,
    ):
        st.session_state["active_category"] = category_id
        st.rerun()

history = st.session_state["view_history"]
if history:
    st.markdown(
        f'<div class="session-strip">Phiên của bạn: đã xem {len(history)} sản phẩm · '
        f'Sản phẩm gần nhất: #{history[0]}</div>',
        unsafe_allow_html=True,
    )

if st.session_state["selected_item"] is not None:
    selected = products.loc[
        products["itemid"] == st.session_state["selected_item"]
    ]
    if not selected.empty:
        selected_product = selected.iloc[0]
        detail_col, action_col = st.columns([1, 3])
        with detail_col:
            st.markdown(
                f'<div class="detail-art">{product_emoji(int(selected_product["itemid"]))}</div>',
                unsafe_allow_html=True,
            )
        with action_col:
            st.markdown(
                f"""
                <div class="detail-card">
                    <div class="product-name">Sản phẩm #{int(selected_product["itemid"])}</div>
                    <div class="product-price">₫{product_price(int(selected_product["itemid"])):,}</div>
                    <div class="product-meta">Danh mục {int(selected_product["item_categoryid"])} ·
                    {int(selected_product["pop_total"]):,} lượt tương tác</div>
                    <div class="notice">Thông tin giá và hình ảnh đang dùng dữ liệu minh hoạ.</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            detail_add, detail_close = st.columns(2)
            if detail_add.button(
                "🛒 Thêm vào giỏ",
                key="detail_add_to_cart",
                type="primary",
                use_container_width=True,
            ):
                cart = dict(st.session_state["cart"])
                item_id = int(selected_product["itemid"])
                cart[item_id] = cart.get(item_id, 0) + 1
                st.session_state["cart"] = cart
                st.session_state["cart_notice"] = f"Đã thêm sản phẩm #{item_id} vào giỏ hàng"
                st.rerun()
            if detail_close.button(
                "Đóng chi tiết",
                key="close_product_detail",
                use_container_width=True,
            ):
                st.session_state["selected_item"] = None
                st.rerun()

filtered_products = products.copy()
active_category = st.session_state["active_category"]
if active_category is not None:
    filtered_products = filtered_products[
        filtered_products["item_categoryid"] == active_category
    ]
if search_term.strip():
    term = search_term.strip().lstrip("#")
    searchable = (
        filtered_products["itemid"].astype(str).str.contains(term, regex=False)
        | filtered_products["item_categoryid"].astype(str).str.contains(term, regex=False)
    )
    filtered_products = filtered_products[searchable]
filtered_products = filtered_products.sort_values(
    ["pop_7d", "pop_total"], ascending=False
)

st.markdown(
    '<div class="notice">Sắp xếp theo tương tác gần đây. Giá và hình ảnh là nội dung minh hoạ.</div>',
    unsafe_allow_html=True,
)

recommendations = recommend_products(history, products, model=recommender)
if recommender is not None:
    recommendation_title = "Dự đoán từ mô hình"
    model_status = "Mô hình đang hoạt động · gợi ý được xếp hạng từ kết quả dự đoán."
else:
    recommendation_title = (
        f"Có thể bạn cũng thích · Danh mục {recommendations.iloc[0]['item_categoryid']}"
        if history and not recommendations.empty
        else "Đang được quan tâm"
    )
    model_status = (
        "Bản UI demo · model chưa được kết nối. Gợi ý tạm dùng danh mục và độ phổ biến; "
        "kết quả model sẽ hiển thị trực tiếp tại đây khi được tích hợp."
    )
st.markdown(
    f'<div class="model-status">{model_status}</div>',
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="section-heading">{recommendation_title}</div>',
    unsafe_allow_html=True,
)
recommendation_columns = st.columns(5)
for column, (_, product) in zip(recommendation_columns, recommendations.iterrows()):
    with column:
        render_product_card(product, "recommendation")
if recommendations.empty:
    st.markdown(
        '<div class="empty-state">Model chưa trả về sản phẩm gợi ý cho phiên này.</div>',
        unsafe_allow_html=True,
    )

st.markdown('<div class="section-heading">🛒 Khám phá sản phẩm</div>', unsafe_allow_html=True)
if filtered_products.empty:
    st.markdown(
        '<div class="empty-state">Không tìm thấy sản phẩm phù hợp. '
        'Hãy thử từ khoá hoặc danh mục khác.</div>',
        unsafe_allow_html=True,
    )
else:
    catalog = filtered_products.head(20)
    for row_start in range(0, len(catalog), 5):
        product_columns = st.columns(5)
        for column, (_, product) in zip(
            product_columns, catalog.iloc[row_start : row_start + 5].iterrows()
        ):
            with column:
                render_product_card(product, f"catalog_{row_start}")

with st.expander("🧺 Xem giỏ hàng"):
    cart = st.session_state["cart"]
    if not cart:
        st.caption("Giỏ hàng của bạn đang trống.")
    else:
        for item_id, quantity in cart.items():
            item_col, remove_col = st.columns([5, 1])
            item_col.write(
                f"• Sản phẩm #{item_id} × {quantity} — giá demo ₫{product_price(item_id):,}"
            )
            if remove_col.button("Xoá", key=f"remove_{item_id}"):
                updated_cart = dict(cart)
                updated_cart.pop(item_id)
                st.session_state["cart"] = updated_cart
                st.rerun()
