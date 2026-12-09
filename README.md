# ML12: Hệ thống Gợi ý Sản phẩm theo Phiên Truy cập cho Khách Ẩn danh

*(Session-Based Product Recommendation for Anonymous Shoppers)*

## 1. Giới thiệu bài toán

Phần lớn người dùng truy cập trang thương mại điện tử không đăng nhập và chỉ ghé thăm trong một phiên ngắn (71% khách trong dữ liệu chỉ có 1 sự kiện). Dự án này xây dựng **hệ thống gợi ý hai tầng (Two-stage)** nhằm dự đoán sản phẩm tiếp theo mà khách hàng sẽ tương tác ngay trong phiên hiện tại, sử dụng dữ liệu phản hồi ngầm (xem, thêm vào giỏ, mua hàng) và đánh giá nghiêm ngặt theo trình tự thời gian.

* **Đầu vào:** Chuỗi sản phẩm đã xem hoặc thêm giỏ trong phiên hiện tại.

* **Đầu ra:** Top 20 sản phẩm gợi ý kèm điểm số và lý do gợi ý (ví dụ: *"Thường được xem cùng..."*).

* **Chỉ số đánh giá chính:** `Recall@20` và `MRR@20` (hoặc `NDCG@20`), kèm độ bao phủ danh mục (Coverage) và độ trễ phản hồi (< 300 ms).

## 2. Dataset sử dụng

* **Tên dataset:** Retailrocket Recommender System Dataset (Phiên bản 2)

* **Nguồn tải:** [Kaggle - Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

* **Giấy phép:** CC BY-NC-SA 4.0 (Phi thương mại, ghi nguồn).

* **Lưu ý:** Không đưa các file dữ liệu lớn (`.csv`) lên Git. Vui lòng chạy script hoặc làm theo hướng dẫn trong thư mục `data/` để tải dữ liệu về máy cục bộ.

## 3. Cấu trúc thư mục dự án

```
ml12-session-recommendation/
├── README.md                   # Hướng dẫn cài đặt, chạy lại kết quả và demo
├── requirements.txt            # Danh sách thư viện và phiên bản sử dụng
├── data/                       # Script/hướng dẫn tải dữ liệu (không chứa file lớn)
│   └── download_data.md
├── notebooks/                  # Các notebook phân tích và thực nghiệm
│   ├── 01_eda.ipynb            # Phân tích dữ liệu, phễu, bot, đuôi dài
│   ├── 02_features.ipynb       # Cắt phiên, chia thời gian, tạo đặc trưng
│   ├── 03_models.ipynb         # Baseline, Tầng 1 (Covisitation/KNN/Item2Vec), Tầng 2 (LightGBM)
│   └── 04_error_analysis.ipynb # Phân tích lỗi, cold-start, popularity bias
├── src/                        # Mã nguồn tái sử dụng (pipeline sạch)
│   ├── preprocessing.py        # Hàm lọc bot, cắt phiên (>30p), gán thuộc tính theo thời điểm
│   ├── features.py             # Tạo đặc trưng sự kiện, sản phẩm, cặp, phiên
│   ├── models.py               # Cài đặt thuật toán truy xuất & xếp hạng lại
│   └── evaluate.py             # Khung đánh giá Recall@20, MRR@20 theo thời gian
├── models/                     # Lưu mô hình đã huấn luyện hoặc link tải
├── app/                        # Ứng dụng demo (Cửa hàng mô phỏng bằng Streamlit)
│   └── app.py
└── reports/                    # Báo cáo PDF, slide thuyết trình và hình ảnh

```

## 4. Hướng dẫn cài đặt và chạy dự án

### Bước 1: Clone kho mã nguồn và cài đặt thư viện

```
git clone https://github.com/NhatChaMuc/Machine_Learning
cd ml12-session-recommendation
pip install -r requirements.txt

```

*(Thư viện cốt lõi đề xuất: `pandas`, `numpy`, `polars`, `scipy`, `scikit-learn`, `gensim`, `lightgbm`, `streamlit`, `matplotlib`)*

### Bước 2: Tải dữ liệu

Tải bộ dữ liệu Retailrocket từ Kaggle và giải nén vào thư mục `data/raw/` gồm các file:

* `events.csv`

* `item_properties_part1.csv`

* `item_properties_part2.csv`

* `category_tree.csv`

### Bước 3: Chạy quy trình thực nghiệm

1. Chạy lần lượt các notebook trong `notebooks/` từ `01_eda.ipynb` đến `04_error_analysis.ipynb` để tái lập kết quả.

2. Hoặc chạy pipeline huấn luyện trong `src/` (cập nhật lệnh chạy cụ thể khi hoàn thiện code).

### Bước 4: Chạy ứng dụng Demo

```
streamlit run app/app.py

```

## 5. Phân công công việc (Tuần 1 - Mốc 1)

* **Thành viên 1:** Phát biểu bài toán, tải dữ liệu, lập từ điển dữ liệu, dựng khung Git.

* **Thành viên 2:** Khảo sát cấu trúc `events.csv` và `item_properties`, viết script đọc dữ liệu tối ưu RAM.