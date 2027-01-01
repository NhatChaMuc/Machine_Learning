# Sloppee · Gợi ý sản phẩm theo phiên truy cập

**ML12** · Dự đoán sản phẩm mà một khách ẩn danh sẽ tương tác ở bước kế tiếp. Sloppee dùng toàn bộ 106.630 mã trong train, chỉ mục đồng xuất hiện và 300 cây LightGBM đã huấn luyện.

![Sloppee với danh sách gợi ý được xếp hạng bằng LightGBM](reports/figures/sloppee.webp)

[Báo cáo trình chiếu 8 trang](reports/ML12_Sloppee.pdf) · [Kết quả kiểm chứng](models/benchmark.json) · [Kiểm thử trên GitHub Actions](https://github.com/NhatChaMuc/Machine_Learning/actions/workflows/verify.yml)

## Chạy demo

Từ thư mục gốc của repo, dùng Python 3.12. Bản demo đã có đủ model và chỉ mục. Bạn có thể chọn một trong hai cách.

**Xuất một file HTML độc lập** bằng thư viện chuẩn của Python. Mở `Sloppee.html` bằng trình duyệt hiện đại có hỗ trợ DecompressionStream. Sau khi xuất, máy trình chiếu chỉ cần trình duyệt.

```bash
python app/app.py --export Sloppee.html
```

**Chạy Streamlit** trên máy cá nhân.

```bash
python -m pip install -r app/requirements.txt
python -m streamlit run app/app.py
```

Cả hai cách đều hoạt động khi không có CSV và Parquet. Tệp HTML nhúng cây, chỉ mục, ảnh và phông chữ. Trình duyệt tự tính thứ tự gợi ý, không gửi lịch sử tương tác ra ngoài. Tên, giá, nhóm hàng, ảnh và giỏ hàng chỉ để minh họa. Hệ thống dùng mã Retailrocket gốc làm đầu vào và không nhận thanh toán.

### Kịch bản trình diễn

1. Mở **Mô hình → Thử phiên mẫu** hoặc xem vài sản phẩm. Phiên lưu tối đa 50 tương tác. Tìm `461686` để mở đúng sản phẩm trên banner.
2. Mở **Mô hình → So sánh** để xem thứ tự của cùng một tập ứng viên trước và sau LightGBM. Điểm là tổng giá trị lá, có thể âm và không phải xác suất mua.
3. Trong **Phiên xem**, đổi thuật toán, chọn 5, 10 hoặc 20 gợi ý và thử ẩn sản phẩm đã tương tác. Dùng mũi tên để duyệt hết danh sách. Xóa lịch sử để trở về phiên trống.
4. **Mã mới** có sáu ví dụ truy vấn ngoài train đã tính trước theo thuộc tính và cây danh mục. **Đánh giá** hiển thị số liệu test cố định. Mua hàng chỉ mô phỏng.

## Kết quả so với mốc kỳ vọng

[Notebook 07](notebooks/07_benchmark.ipynb) tách tương tác cuối của từng phiên làm đích. Dự đoán đúng 11.540 trong 24.501 phiên. Đề bài có 23.374 phiên tham khảo. Hai tập có thể khác thành phần, do đó mọi mức tăng dưới đây đều tính trên cùng tập test của repo.

| Phương pháp | Recall@20 | MRR@20 | NDCG@20 |
|---|---:|---:|---:|
| Đồng xuất hiện chỉ từ mã vừa xem | 0,3620 | 0,1641 | 0,2092 |
| Đồng xuất hiện toàn phiên, lấy thẳng 20 | 0,4664 | 0,2145 | 0,2739 |
| 20 mã đầu trong 50 ứng viên | 0,4603 | 0,2139 | 0,2722 |
| **LightGBM xếp lại cùng 50 ứng viên** | **0,4710** | **0,2774** | **0,3219** |

- **Đạt Recall@20 ≥ 0,36** với chênh lệch 11,10 điểm phần trăm.
- **Đạt yêu cầu cải thiện MRR@20** với mức tăng 0,0635, tương đương 29,7% trên cùng tập ứng viên. MRR@20 cũng cao hơn kết quả lấy thẳng 20 và truy xuất chỉ từ mã cuối.
- Candidate Recall@50 đạt 0,5132. Coverage@20 đạt 40,85%. Độ trễ Python trung bình 0,87 ms và P95 1,28 ms trên 300 tiền tố test, không bao gồm thời gian mở trang. Notebook 04 đo riêng 1.000 phiên. Độ trễ trên máy khác có thể thay đổi.
- **Điều kiện quan trọng** là cho phép gợi ý lại. Có 23,81% phiên có đích trùng mã trong tiền tố. Recall@20 trên nhóm đích không lặp là 0,3062. Nếu loại mã đã tương tác trên toàn bộ test, Recall@20 còn 0,2392, dưới ngưỡng. Xem [hai chính sách kiểm soát](models/protocols.json). Mặc định demo giữ thứ tự tự nhiên của LightGBM. Khi bật ẩn và có quá ít ứng viên chưa xem, demo mở rộng tập ứng viên để hiển thị đủ K.
- Các baseline phổ biến và KNN trong [bảng tổng hợp](models/evaluation.json) loại mã đã xem. Hai phương pháp đồng xuất hiện và LightGBM cho phép lặp. Đánh giá của tầng xếp hạng ở bảng trên giữ nguyên tập ứng viên, không ép mã lặp lên đầu.

### Phần mở rộng cho sản phẩm mới

[Notebook 07](notebooks/07_benchmark.ipynb) chụp thông tin sản phẩm trước khi tập test bắt đầu. Bộ gợi ý dùng danh mục, danh mục cha, cờ khả dụng và hai thuộc tính ẩn danh 6, 790. Trên 3.708 phiên có mã gần nhất chưa xuất hiện trong train, bộ gợi ý trả được kết quả cho 2.495 phiên. Tính cả phiên trống, Recall@20 đạt **0,1548** so với **0,0027** khi dùng độ phổ biến. Đây là thí nghiệm riêng, không cộng vào kết quả chính. [Xem ví dụ](models/cold_start.json).

## Tái lập thí nghiệm

Dùng môi trường Python 3.12 riêng và khoảng 16 GB RAM để thuận tiện khi chạy đầy đủ. Không cần GPU. [Tải bốn CSV](data/download_data.md) vào `data/raw/`. Cài Node.js 22 trở lên nếu muốn chạy đối chiếu toàn bộ JavaScript trong 07. Demo không cần Node.js.

```bash
python -m pip install -r requirements.txt
python -m playwright install chromium
python -m jupyterlab
```

Mở các notebook từ thư mục `notebooks/`. Mỗi notebook chạy bằng **Restart Kernel and Run All**. Các bước dùng chung gọi `%run ./00_core.ipynb`. Không có module Python trong `src/`. File Python duy nhất của dự án là [ứng dụng demo](app/app.py).

| Notebook | Vai trò |
|---|---|
| [00 · Thành phần dùng chung](notebooks/00_core.ipynb) | Định nghĩa bộ truy xuất, 14 đặc trưng, LambdaRank và chỉ số. Các bước khác tự nạp. |
| [01 · Khảo sát](notebooks/01_eda.ipynb) | Phân tích 2.756.101 sự kiện, phễu hành vi, độ phổ biến và khoảng nghỉ. |
| [02 · Tiền xử lý](notebooks/02_features.ipynb) | Bỏ trùng, lọc visitor trên 500 sự kiện, cắt phiên sau 30 phút nghỉ, gộp lượt xem lặp liên tiếp, giữ phiên từ hai sự kiện. Chia 229.232 / 24.216 / 24.501 phiên theo thời điểm bắt đầu, với hai cửa sổ cuối mỗi cửa sổ 14 ngày. |
| [03 · Mô hình](notebooks/03_models.ipynb) | Đánh giá bảy phương pháp. Tạo nhóm huấn luyện bằng cách chia nội bộ train theo thời gian 80/20, thử bốn cấu hình trên validation, xuất [cây gốc](models/sloppee_ranker.lgb) và chỉ số. |
| [04 · Phân tích lỗi](notebooks/04_error_analysis.ipynb) | Nạp lại cây, kiểm tra chỉ số, đo độ trễ, phân tích độ phủ, lỗi truy xuất và thiên lệch. |
| [05 · Ablation](notebooks/05_ablation.ipynb) | [So sánh sáu cấu hình](reports/ablation.csv). RMSE tính trên 50 ứng viên sau hiệu chỉnh isotonic bằng validation. |
| [06 · Đóng gói](notebooks/06_export.ipynb) | Xuất chỉ mục nén và bảy phiên tham chiếu, không chứa thông tin nhận dạng của khách. |
| [07 · Kiểm chứng](notebooks/07_benchmark.ipynb) | Kiểm tra hai mốc, xuất [kết quả](models/benchmark.json) và ví dụ cold-start, đối chiếu Top 20 của web và Python. |
| [08 · Kiểm thử](notebooks/08_checks.ipynb) | Chạy độc lập với dữ liệu thô. Kiểm tra chỉ số, tệp xuất, giao diện desktop và mobile trên Chromium. |
| [09 · Báo cáo](notebooks/09_report.ipynb) | Tạo lại [báo cáo PDF khổ ngang](reports/ML12_Sloppee.pdf) để đọc hoặc trình chiếu. |

Muốn tái huấn luyện rồi đổi model trên web, chạy 02 → 03 → 06 → 07 và khởi động lại Streamlit hoặc xuất lại HTML. Chạy cả 04 và 05 để cập nhật phân tích trước 08 và 09. Không ghép các tệp model từ các lần huấn luyện khác nhau. Khi khởi động, web kiểm tra SHA-256 và so sánh 140 vị trí tham chiếu.

## Nguồn và giới hạn

[Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset) của Retailrocket, [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Chỉ mục và dữ liệu dẫn xuất đã được xử lý, tổng hợp và chia sẻ theo cùng giấy phép phi thương mại. Không đưa CSV hoặc nhật ký phiên gốc lên Git. Ảnh sản phẩm do AI tạo để minh họa. [Be Vietnam Pro](app/assets/fonts/OFL.txt) dùng giấy phép SIL Open Font License.
