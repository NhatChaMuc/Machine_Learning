"""Sloppee · giao diện Streamlit và bản HTML dùng chung một bộ suy luận."""
from __future__ import annotations

import base64
import gzip
import hashlib
import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
MODELS = APP.parent / "models"
ASSETS = APP / "assets"


def encode(raw: bytes) -> str:
    return base64.b64encode(raw).decode("ascii")


def load_demo():
    """Chỉ đọc bản xuất đã kiểm tra. Không huấn luyện hoặc nạp pickle trong web."""
    manifest = json.loads((MODELS / "demo.json").read_text(encoding="utf-8"))
    if manifest["version"] != 1:
        raise ValueError("Phiên bản mô hình chưa được hỗ trợ.")
    files = {}
    for name in ("sloppee_ranker.lgb", "retrieval.json.gz", "evaluation.json"):
        content = (MODELS / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != manifest["files"][name]:
            raise ValueError(f"{name} không khớp với bản xuất của notebook 06.")
        files[name] = content
    return {
        "manifest": manifest,
        "index": encode(files["retrieval.json.gz"]),
        "model": encode(gzip.compress(files["sloppee_ranker.lgb"], mtime=0)),
        "evaluation": json.loads(files["evaluation.json"]),
        "cold": json.loads((MODELS / "cold_start.json").read_text(encoding="utf-8")),
        "benchmark": json.loads((MODELS / "benchmark.json").read_text(encoding="utf-8")),
    }


def stylesheet():
    fonts = []
    for weight in (400, 600, 700):
        for lang in ("latin", "vietnamese"):
            path = ASSETS / "fonts" / f"be-vietnam-pro-{lang}-{weight}-normal.woff2"
            subset = "" if lang == "latin" else (
                "unicode-range:U+102-103,U+110-111,U+128-129,U+168-169,U+1A0-1A1,"
                "U+1AF-1B0,U+300-301,U+303-304,U+306,U+308-309,U+31B,U+323,U+1EA0-1EF9,U+20AB;"
            )
            fonts.append(
                f"@font-face{{font-family:BeViet;font-weight:{weight};font-display:swap;"
                f"src:url(data:font/woff2;base64,{encode(path.read_bytes())}) format('woff2');{subset}}}"
            )
    css = (APP / "shop.css").read_text(encoding="utf-8")
    for name in ("aura", "catalog"):
        css = css.replace(f"{name}.webp", "data:image/webp;base64," + encode((ASSETS / f"{name}.webp").read_bytes()))
    return "".join(fonts), css


ROOT = '<div id="shop" lang="vi"><div class="boot" role="status">Đang mở Sloppee…</div></div>'


def script():
    return "\n".join((APP / file).read_text(encoding="utf-8") for file in ("rank.js", "shop.js"))


def export_html(target: Path):
    """Tạo tệp tự chứa. Không cần máy chủ, kết nối mạng hay thư viện bên ngoài."""
    data = json.dumps(load_demo(), separators=(",", ":")).replace("<", r"\u003c")
    fonts, css = stylesheet()
    license_text = (ASSETS / "fonts/OFL.txt").read_text(encoding="utf-8")
    target.write_text(
        '<!doctype html><html lang="vi"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<title>Sloppee · Khám phá</title><style>body{margin:0}' + fonts + css + "</style></head>"
        "<body>" + ROOT + "<script>" + script() + "\nmount(document.querySelector('#shop')," + data
        + ");</script><!--\n" + license_text + "\n--></body></html>",
        encoding="utf-8",
    )


def main():
    import streamlit as st

    st.set_page_config(page_title="Sloppee · Khám phá", layout="wide", initial_sidebar_state="collapsed")
    try:
        data = st.cache_resource(show_spinner=False)(load_demo)()
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Không mở được bộ mô hình. {error}")
        st.info("Khôi phục thư mục models từ cùng bản phát hành hoặc chạy lần lượt notebook 02, 03 và 06.")
        st.stop()
    fonts, css = stylesheet()
    st.html("<style>" + fonts + """
        header[data-testid="stHeader"], [data-testid="stToolbar"], .stAppDeployButton {display:none}
        .stMainBlockContainer {max-width:none; padding:0}
        .stApp {background:white}
        [data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"] {gap:0}
        </style>""")
    component = st.components.v2.component(
        "sloppee", html=ROOT, css=css, js=script() + """
        export default function({parentElement, data}) {
            const root = parentElement.querySelector('#shop');
            if (root && !root.dataset.mounted) mount(root, data);
        }""",
    )
    component(data=data, key="storefront")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--export":
        export_html(Path(sys.argv[2]))
    else:
        main()
