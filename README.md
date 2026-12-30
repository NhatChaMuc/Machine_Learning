# ML12: Gợi ý sản phẩm theo phiên truy cập cho khách ẩn danh

*Session-Based Product Recommendation for Anonymous Shoppers*

## 1. Bài toán

Nhiều khách vào trang thương mại điện tử không đăng nhập và chỉ ghé trong một phiên ngắn. Dự án dự đoán sản phẩm khách sẽ tương tác tiếp theo, dựa trên các sản phẩm vừa tương tác trong phiên.

- **Đầu vào:** chuỗi sản phẩm trong phiên hiện tại.
- **Đầu ra:** top 20 sản phẩm gợi ý.
- **Chỉ số chính:** Recall@20, MRR@20, NDCG@20. Chỉ số phụ: Coverage@20, RMSE, độ trễ (mục tiêu dưới 300 ms).

## 2. Dữ liệu

[Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset), giấy phép CC BY-NC-SA 4.0 (phi thương mại, ghi nguồn).

Tiền xử lý: bỏ dòng trùng, loại visitor có hơn 500 sự kiện (nghi là bot), cắt phiên khi nghỉ quá 30 phút, gộp lượt xem trùng liên tiếp và chia train / validation / test theo thời gian (14 ngày cho validation, 14 ngày cuối cho test).

## 3. Mô hình

Hệ thống gồm hai tầng:

1. **Tạo 100 ứng viên:** weighted co-visitation, có sản phẩm đã xem trong phiên, bổ sung bằng sản phẩm phổ biến cùng danh mục và toàn sàn.
2. **Xếp hạng lại:** LightGBM Ranker (LambdaRank) chọn top 20.

Dùng để đối chiếu: Recent Popularity, Same-Category Popularity, Item-KNN, Session-KNN và Item2Vec.

## 4. Kết quả trên tập test

| Phương pháp | Recall@20 | MRR@20 | NDCG@20 | Coverage@20 |
|---|---:|---:|---:|---:|
| Recent Popularity | 0,0085 | 0,0021 | 0,0035 | 0,0002 |
| Same-Category Popularity | 0,1594 | 0,0458 | 0,0706 | 0,1256 |
| Item-KNN | 0,1805 | 0,0645 | 0,0902 | 0,5217 |
| Session-KNN | 0,1593 | 0,0716 | 0,0915 | 0,2708 |
| Item2Vec | 0,1026 | 0,0347 | 0,0497 | 0,3442 |
| Weighted Co-visitation | 0,4664 | 0,2145 | 0,2739 | 0,4299 |
| **Co-visitation + LightGBM** | **0,4659** | **0,2764** | **0,3201** | 0,4111 |

Mô hình hai tầng: Candidate Recall 0,5306; độ trễ trung bình 3,4 ms, P95 4,2 ms.

### Đóng góp của tiền xử lý, mô hình và tinh chỉnh

| Dữ liệu | Mô hình | Recall@20 | MRR@20 | NDCG@20 | RMSE |
|---|---|---:|---:|---:|---:|
| Thô | Co-visitation | 0,4719 | 0,2150 | 0,2754 | 0,0720 |
| Thô | LightGBM mặc định | 0,4742 | 0,2576 | 0,3079 | 0,0703 |
| Thô | LightGBM tinh chỉnh | 0,4746 | 0,2574 | 0,3078 | 0,0705 |
| Đã xử lý | Co-visitation | 0,4664 | 0,2145 | 0,2739 | 0,0703 |
| Đã xử lý | LightGBM mặc định | 0,4650 | 0,2761 | 0,3197 | 0,0673 |
| Đã xử lý | LightGBM tinh chỉnh | 0,4659 | 0,2764 | 0,3201 | 0,0672 |

- LightGBM đóng góp nhiều nhất, chủ yếu cải thiện thứ hạng (MRR, NDCG).
- Tiền xử lý giúp LightGBM xếp hạng tốt hơn nhưng làm Recall@20 giảm nhẹ.
- Tinh chỉnh tham số gần như không tạo khác biệt.

RMSE (càng thấp càng tốt) đo giữa xác suất đã hiệu chỉnh bằng isotonic regression (học trên validation) và nhãn 0/1 của 100 ứng viên. Phần lớn nhãn là 0 nên giá trị nhỏ không có nghĩa là mô hình gần như hoàn hảo.

## 5. Cấu trúc thư mục

```
├── app/app.py          # Demo Sloppee (Streamlit)
├── data/               # Hướng dẫn tải dữ liệu
├── models/             # Kết quả đánh giá và model đã huấn luyện
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_features.ipynb
│   ├── 03_models.ipynb
│   ├── 04_error_analysis.ipynb
│   └── 05_ablation.ipynb
├── reports/            # Hình và bảng kết quả
├── src/                # preprocessing, features, models, evaluate
└── requirements.txt
```

## 6. Cách chạy

Nên dùng máy có từ 16 GB RAM, không cần GPU.

```bash
git clone https://github.com/NhatChaMuc/Machine_Learning
cd Machine_Learning
pip install -r requirements.txt
```

Tải dữ liệu theo [data/download_data.md](data/download_data.md), đặt 4 file CSV vào `data/raw/`.

Chạy các notebook theo thứ tự từ `01` đến `05` (chọn **Run All**). Notebook `02` tạo dữ liệu trong `data/processed/`, notebook `03` lưu model vào `models/sloppee_ranker.joblib`.

Mở demo:

```bash
streamlit run app/app.py
```

Demo cần dữ liệu đã xử lý từ notebook `02`; để dùng mô hình hai tầng cần chạy thêm notebook `03`.

## 7. Hạn chế

- Sản phẩm chưa xuất hiện trong train khó gợi ý hơn nhiều (Recall@20 0,223 so với 0,505).
- Dữ liệu không có tên, ảnh, giá thật nên các thông tin này trên demo chỉ để minh họa.
- Hướng mở rộng: gợi ý theo nội dung cho sản phẩm mới, thử GRU4Rec.
