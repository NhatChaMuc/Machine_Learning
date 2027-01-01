# Sloppee · Gợi ý sản phẩm theo phiên truy cập

ML12 dự đoán sản phẩm tiếp theo khách ẩn danh sẽ tương tác. Hệ thống chọn 50 ứng viên bằng đồng xuất hiện có trọng số, sau đó dùng LightGBM với 14 đặc trưng để xếp hạng.

[Báo cáo 8 trang](reports/ML12_Sloppee.pdf) · [Kết quả kiểm chứng](models/benchmark.json) · [Kiểm thử tự động](https://github.com/NhatChaMuc/Machine_Learning/actions/workflows/verify.yml)

![Giao diện Sloppee](reports/figures/sloppee.webp)

## Chạy demo

Repo đã có model và chỉ mục cho 106.630 mã sản phẩm. Chạy từ thư mục gốc với Python 3.12, không cần tải dữ liệu hoặc chạy notebook.

**Bản offline** dùng thư viện chuẩn của Python. Sau khi xuất, mở `Sloppee.html` bằng trình duyệt hiện đại.

```bash
python app/app.py --export Sloppee.html
```

**Bản Streamlit** dùng cùng bộ suy luận trong trình duyệt.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Mở **Mô hình → Thử phiên mẫu**, rồi chọn **So sánh** để xem thứ hạng trước và sau LightGBM. Demo dùng tối đa 50 mã tương tác gần nhất. Tên, giá và ảnh chỉ để minh họa. Giỏ hàng không phát sinh giao dịch thật.

## Quy trình học máy

Để huấn luyện lại, [tải bốn CSV](data/download_data.md), cài `python -m pip install -r requirements.txt` rồi mở `python -m jupyterlab`. Trong từng notebook, chọn **Restart Kernel and Run All**. Chỉ cần chạy **02 và 03** để tạo lại model và dữ liệu cho web. Sau đó khởi động lại Streamlit hoặc xuất lại HTML.

| Notebook | Nội dung |
|---|---|
| [01 · Khảo sát](notebooks/01_eda.ipynb) | Phân tích 2.756.101 sự kiện và hành vi theo phiên. |
| [02 · Tiền xử lý](notebooks/02_features.ipynb) | Làm sạch, cắt phiên, chia tập theo thời gian và tạo đặc trưng. |
| [03 · Mô hình](notebooks/03_models.ipynb) | Huấn luyện, kiểm chứng hai mốc, gợi ý cho sản phẩm mới và xuất model. |
| [04 · Đánh giá](notebooks/04_error_analysis.ipynb) | Phân tích lỗi, đo độ trễ và đối chiếu kết quả với web. |
| [05 · Ablation](notebooks/05_ablation.ipynb) | [So sánh sáu cấu hình](reports/ablation.csv) để đo đóng góp của tiền xử lý, LightGBM và tinh chỉnh tham số. |

Các notebook 03, 04 và 05 tự nạp [00 · Hàm dùng chung](notebooks/00_core.ipynb). Sau 02 và 03, bạn có thể chạy 04 và 05 độc lập. Bước đối chiếu Top 20 trong 04 dùng Node.js 22 trở lên nếu có.

## Kết quả

Dự đoán đúng 11.540 trên 24.501 phiên test, vượt mốc Recall@20 ≥ 0,36. Mốc tham khảo của đề bài dùng 23.374 phiên. Các hàng dưới đây dùng cùng tập test của repo.

| Phương pháp | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|
| Đồng xuất hiện từ mã cuối | 0,3620 | 0,1641 | 0,2092 |
| Đồng xuất hiện toàn phiên, lấy thẳng 20 | 0,4664 | 0,2145 | 0,2739 |
| Trước khi xếp lại 50 ứng viên | 0,4603 | 0,2139 | 0,2722 |
| **Sau khi xếp lại bằng LightGBM** | **0,4710** | **0,2774** | **0,3219** |

MRR@20 tăng 29,7% trên cùng 50 ứng viên. Mặc định cho phép gợi ý lại vì 23,81% phiên có mã đích lặp. Nếu [loại mã đã xem](models/protocols.json), Recall@20 còn 0,2392. Xem [kết quả đầy đủ](models/evaluation.json).

[Thử nghiệm sản phẩm mới](models/cold_start.json) dùng thuộc tính và cây danh mục trên 3.708 phiên có mã vừa xem chưa xuất hiện trong train. Recall@20 đạt 0,1548 so với 0,0027 khi chỉ dùng độ phổ biến. Kết quả này tính riêng.

## Nguồn

[Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) của Retailrocket, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Chỉ mục và dữ liệu dẫn xuất được tổng hợp, chia sẻ theo cùng giấy phép phi thương mại. Ảnh minh họa do AI tạo. [Be Vietnam Pro](app/assets/fonts/OFL.txt) dùng giấy phép SIL Open Font License.
