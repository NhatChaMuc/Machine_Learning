# ML12: Hệ thống Gợi ý Sản phẩm theo Phiên Truy cập cho Khách Ẩn danh

*(Session-Based Product Recommendation for Anonymous Shoppers)*

## 1. Giới thiệu bài toán

Phần lớn người dùng truy cập trang thương mại điện tử không đăng nhập và chỉ ghé thăm trong một phiên ngắn (71% khách trong dữ liệu chỉ có 1 sự kiện). Dự án này xây dựng **hệ thống gợi ý hai tầng (Two-stage)** nhằm dự đoán sản phẩm tiếp theo mà khách hàng sẽ tương tác ngay trong phiên hiện tại, sử dụng dữ liệu phản hồi ngầm (xem, thêm vào giỏ, mua hàng) và đánh giá nghiêm ngặt theo trình tự thời gian.

* **Đầu vào:** Chuỗi sản phẩm đã xem hoặc thêm giỏ trong phiên hiện tại.

* **Đầu ra:** Top 20 sản phẩm gợi ý kèm điểm số và lý do gợi ý (ví dụ: *"Thường được xem cùng..."*).

* **Chỉ số đánh giá chính:** `Recall@20` và `MRR@20` (hoặc `NDCG@20`), kèm độ bao phủ danh mục (Coverage), tỷ lệ gợi ý sản phẩm mới/đuôi dài và độ trễ phản hồi (< 300 ms).

### Danh mục dữ liệu

| Tệp | Cột | Ý nghĩa |
|---|---|---|
| `events.csv` | `timestamp` | Thời điểm sự kiện, Unix epoch theo mili giây. |
| `events.csv` | `visitorid` | Mã khách truy cập ẩn danh. |
| `events.csv` | `event` | Loại tương tác: `view`, `addtocart` hoặc `transaction`. |
| `events.csv` | `itemid` | Mã sản phẩm được tương tác. |
| `events.csv` | `transactionid` | Mã giao dịch; có thể trống với sự kiện không phải mua hàng. |
| `item_properties_part1.csv`, `item_properties_part2.csv` | `timestamp`, `itemid`, `property`, `value` | Lịch sử thuộc tính sản phẩm theo thời gian; pipeline dùng `categoryid` và `available`. |
| `category_tree.csv` | `categoryid`, `parentid` | Danh mục sản phẩm và danh mục cha. |

## 2. Kiến trúc mục tiêu và thuật toán dự kiến

Do đặc thù thương mại điện tử có đa số khách vãng lai (71% khách chỉ có 1 sự kiện) và tập sản phẩm lớn (~235.000 sản phẩm), dự án định hướng xây dựng **kiến trúc gợi ý hai tầng (Two-stage Recommender System)** để cân bằng **độ phủ ứng viên**, **độ chính xác xếp hạng** và mục tiêu **độ trễ dưới 300 ms**. Demo dùng weighted co-visitation kết hợp LightGBM Ranker; notebook 03 cũng thực nghiệm Item-KNN, Session-KNN và Item2Vec. Content-based fallback và GRU4Rec vẫn là hướng mở rộng.

### 2.1. Nhóm Baseline (Mốc đối chiếu không dùng ML)
* **Recent Popularity (Phổ biến gần đây):** Gợi ý top sản phẩm được tương tác nhiều nhất trong cửa sổ 7 ngày gần nhất trước thời điểm phiên.
* **Same-Category Popularity (Phổ biến cùng danh mục):** Gợi ý sản phẩm phổ biến thuộc cùng `categoryid` với sản phẩm khách vừa xem.

### 2.2. Tầng 1: Truy xuất ứng viên (Candidate Retrieval — Top 50–100 sản phẩm)
Mục tiêu của Tầng 1 là rút gọn từ ~235.000 sản phẩm xuống 50–100 ứng viên tiềm năng nhất trong vài mili-giây, tối ưu `Recall@K` (trần hiệu năng của toàn hệ thống):
* **Weighted Co-visitation (Đồng xuất hiện có trọng số):** Tính mức độ đồng xuất hiện giữa các cặp sản phẩm trong cùng phiên lịch sử, có gán trọng số theo loại hành vi (`view < addtocart < transaction`) và độ gần về vị trí/thời gian trong phiên. Giúp sinh lý do gợi ý trực quan (*"Thường được xem cùng..."*).
* **Item-KNN / Session-KNN (dùng ma trận thưa SciPy):**
  * *Item-KNN:* Đo độ tương đồng (Cosine / BM25) giữa vector tương tác của các sản phẩm.
  * *Session-KNN:* Tìm các phiên quá khứ có chuỗi hành vi tương đồng với phiên hiện tại (ưu tiên sự kiện gần nhất) để trích xuất sản phẩm tiếp theo.
* **Item2Vec (Word2Vec trên phiên bằng `gensim`):** Xem mỗi phiên là một "câu" và mỗi `itemid` là một "từ" để học vector biểu diễn (embedding), giúp tìm các sản phẩm thay thế hoặc bổ sung có cùng ngữ cảnh dù ít đồng xuất hiện trực tiếp.
* **Category / Content Fallback (hướng mở rộng):** Dự kiến xử lý sản phẩm mới bằng cây danh mục (`category_tree.csv`) và thuộc tính sản phẩm; hiện chưa được tích hợp vào recommender hoặc demo.

### 2.3. Tầng 2: Xếp hạng lại (Re-ranking — Top 20 sản phẩm)
Mục tiêu của Tầng 2 là sắp xếp lại 50–100 ứng viên từ Tầng 1 để đưa sản phẩm đúng lên vị trí cao nhất, tối ưu `MRR@20` / `NDCG@20`:
* **LightGBM Ranker (`LGBMRanker` với `objective="lambdarank"`):** Mô hình dùng trong demo. Ranker dùng 14 đặc trưng: điểm co-visitation (cả phiên, sản phẩm cuối), độ phổ biến toàn cục/7 ngày, danh mục trùng với phiên, quy mô danh mục, recency nguồn, thứ hạng ứng viên, độ dài phiên, availability và 3 đặc trưng xem lại (`in_session`, `repeat_rank`, `repeat_count`). Item-KNN, Session-KNN, Item2Vec được so sánh riêng trong notebook, chưa dùng làm đặc trưng cho ranker.
* *(Tùy chọn mở rộng)* **GRU4Rec nhỏ:** Mạng hồi quy (RNN/GRU) học trực tiếp chuỗi thứ tự sự kiện để so sánh với mô hình cây quyết định.

## 3. Dataset sử dụng

* **Tên dataset:** Retailrocket Recommender System Dataset (Phiên bản 2)

* **Nguồn tải:** [Kaggle - Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

* **Giấy phép:** CC BY-NC-SA 4.0 (Phi thương mại, ghi nguồn).

* **Lưu ý:** Không đưa các file dữ liệu lớn (`.csv`) lên Git. Vui lòng chạy script hoặc làm theo hướng dẫn trong thư mục `data/` để tải dữ liệu về máy cục bộ.

## 4. Cấu trúc thư mục dự án

```
Machine_Learning/
├── README.md                   # Hướng dẫn cài đặt, chạy lại kết quả và demo
├── requirements.txt            # Danh sách thư viện và phiên bản sử dụng
├── data/                       # Script/hướng dẫn tải dữ liệu (không chứa file lớn)
│   └── download_data.md
├── notebooks/                  # Các notebook phân tích và thực nghiệm
│   ├── 01_eda.ipynb            # Phân tích dữ liệu, phễu, bot, đuôi dài
│   ├── 02_features.ipynb       # Cắt phiên, chia thời gian, tạo đặc trưng
│   ├── 03_models.ipynb         # Baseline, Tầng 1 (Covisitation/KNN/Item2Vec), Tầng 2 (LightGBM)
│   ├── 04_error_analysis.ipynb # Phân tích lỗi, cold-start, popularity bias
│   └── 05_ablation.ipynb       # Đóng góp của tiền xử lý, model, tinh chỉnh; RMSE
├── src/                        # Mã nguồn tái sử dụng (pipeline sạch)
│   ├── preprocessing.py        # Đọc dữ liệu sự kiện gốc với kiểu dữ liệu tiết kiệm RAM
│   ├── features.py             # Trọng số sự kiện và bảng weighted co-visitation
│   ├── models.py               # Cài đặt thuật toán truy xuất & xếp hạng lại
│   └── evaluate.py             # Khung đánh giá Recall@20, MRR@20 theo thời gian
├── models/                     # Lưu mô hình đã huấn luyện hoặc link tải
├── app/                        # Cửa hàng demo Sloppee (Streamlit + HTML/CSS)
│   └── app.py
└── reports/                    # Báo cáo PDF, slide thuyết trình và hình ảnh

```

## 5. Hướng dẫn cài đặt và chạy dự án

### Môi trường thực thi: Local vs Google Colab

* **Chạy trên máy cá nhân (Local):**
  * **Khả thi hoàn toàn** với máy **16 GB RAM** (không bắt buộc GPU) cho toàn bộ pipeline chính (Co-visitation, Item-KNN/Session-KNN, Item2Vec, LightGBM Ranker) và ứng dụng demo Streamlit.
  * **Lưu ý tối ưu RAM khi chạy local:**
    * Dùng `polars` hoặc đọc theo chunk (`chunksize`) khi xử lý `item_properties_part1/2.csv` (~987 MB giải nén), chỉ giữ các cột cần thiết (`timestamp`, `itemid`, `categoryid`, `available`).
    * Biểu diễn ma trận đồng xuất hiện và KNN bằng `scipy.sparse`.
    * Khi tạo tập huấn luyện Tầng 2 (LightGBM), lấy mẫu phiên thay vì dùng toàn bộ để tránh tràn RAM (cấu hình được chọn: khoảng 13.800 phiên huấn luyện, 100 ứng viên/phiên).
* **Chạy trên Google Colab (Khuyến nghị khi train nặng hoặc đồng bộ nhóm):**
  * Nên dùng **Google Colab** (hoặc Kaggle Notebook) nếu muốn: (1) huấn luyện trên toàn bộ tập ứng viên không lấy mẫu, (2) thử nghiệm mô hình Deep Learning tùy chọn **GRU4Rec** (cần GPU T4 miễn phí), hoặc (3) đảm bảo môi trường chạy đồng nhất giữa các thành viên.
  * **Quy trình khuyến nghị khi dùng Colab:** Tải dataset trực tiếp trên Colab (qua Kaggle API hoặc Google Drive), chạy các notebook `01_eda.ipynb` – `05_ablation.ipynb`, lưu các file model/artifact nhẹ (`.pkl`, `.txt`, `.model`) vào thư mục `models/` để phục vụ chạy demo Streamlit ở local.

### Bước 1: Clone kho mã nguồn và cài đặt thư viện

```
git clone https://github.com/NhatChaMuc/Machine_Learning
cd Machine_Learning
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

1. Chạy notebook `01_eda.ipynb` và `02_features.ipynb` để khảo sát dữ liệu và tạo các tệp
   Parquet trong `data/processed/`.
2. Mở `notebooks/03_models.ipynb` và chọn **Run All** để chạy thực nghiệm:

   ```
   python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.cwd=notebooks notebooks/03_models.ipynb
   ```

   Notebook so sánh hai baseline và bốn phương pháp truy xuất (weighted co-visitation,
   Item-KNN, Session-KNN, Item2Vec), chọn LightGBM Ranker bằng validation rồi đánh giá test.
   Kết quả từng bước được lưu trong notebook; model và báo cáo cuối được ghi tại
   `models/sloppee_ranker.joblib` và `models/evaluation.json`.

   Kết quả lần chạy hiện tại. Cấu hình chọn theo MRR@20 validation: 100 ứng viên, 200 cây,
   31 lá, learning rate 0,05. Cách đánh giá: đoán sản phẩm cuối của phiên, **cho phép gợi ý
   lại sản phẩm đã xem**.

   **Validation**

   | Phương pháp | Recall@20 | MRR@20 | NDCG@20 | Coverage@20 |
   |---|---:|---:|---:|---:|
   | Recent Popularity | 0.011 | 0.002 | 0.004 | 0.0002 |
   | Same-Category Popularity | 0.171 | 0.051 | 0.077 | 0.127 |
   | Co-visitation (Recall@50 = 0.557) | 0.494 | 0.232 | 0.294 | 0.433 |
   | Item-KNN | 0.197 | 0.070 | 0.098 | 0.537 |
   | Session-KNN | 0.185 | 0.085 | 0.107 | 0.280 |
   | Item2Vec | 0.110 | 0.039 | 0.055 | 0.348 |
   | **Two-Stage (Co-visitation + LightGBM)** | **0.502** | **0.297** | **0.344** | **0.416** |

   **Test**

   | Phương pháp | Recall@20 | MRR@20 | NDCG@20 |
   |---|---:|---:|---:|
   | Same-Category Popularity | 0.159 | 0.046 | 0.071 |
   | Co-visitation | 0.466 | 0.215 | 0.274 |
   | **Two-Stage** | **0.466** | **0.276** | **0.320** |

   * Trên test, tầng xếp hạng **không làm tăng Recall@20** so với co-visitation; nó đẩy sản
     phẩm đúng lên hạng cao hơn (MRR@20 0.215 → 0.276).
   * Candidate Recall@100 trên test: 0.531. Độ trễ model: trung bình 3.4 ms, P95 4.2 ms.
   * Sản phẩm đích chưa thấy trong train vẫn khó hơn: Recall@20 0.223 so với 0.505.
   * Các baseline ở hai bảng trên không tự chèn sản phẩm đã xem. Khi áp cùng một luật
     "đưa sản phẩm đã xem lên đầu" cho mọi phương pháp (test), Same-Category đạt Recall@20
     0.391, Co-visitation 0.455, Two-Stage 0.466. Nếu loại sản phẩm đã xem khỏi gợi ý:
     0.159, 0.223 và 0.233.

   **Đóng góp của từng phần** (`05_ablation.ipynb`, cùng tập test)

   | Dữ liệu | Model | Recall@20 | MRR@20 | RMSE |
   |---|---|---:|---:|---:|
   | Thô | Co-visitation | 0.472 | 0.215 | 0.0720 |
   | Thô | LightGBM mặc định | 0.474 | 0.258 | 0.0703 |
   | Thô | LightGBM tinh chỉnh | 0.475 | 0.257 | 0.0705 |
   | Đã xử lý | Co-visitation | 0.466 | 0.215 | 0.0703 |
   | Đã xử lý | LightGBM mặc định | 0.465 | 0.276 | 0.0673 |
   | Đã xử lý | LightGBM tinh chỉnh | 0.466 | 0.276 | 0.0672 |

   LightGBM đóng góp nhiều nhất vào MRR@20; tiền xử lý giúp thêm khi có LightGBM nhưng không
   làm tăng Recall@20; tinh chỉnh gần như không đáng kể. "Thô" vẫn phải cắt phiên 30 phút và
   gắn `categoryid`/`available`. RMSE tính trên xác suất đã hiệu chỉnh của 100 ứng viên, đa số
   có nhãn 0, nên chỉ dùng để tham khảo.

   Cần cài các dependency trong `requirements.txt` trước khi chạy. Notebook sử dụng dữ liệu
   đã xử lý và có thể cần nhiều thời gian/bộ nhớ do thực nghiệm KNN trên toàn tập train.
   Artifact model bị loại khỏi Git theo `.gitignore`; mỗi môi trường cần tự chạy notebook để
   tạo model cục bộ.

### Bước 4: Chạy giao diện Sloppee

```
streamlit run app/app.py

```

Mở URL được Streamlit hiển thị (mặc định `http://localhost:8501`). Giao diện hiện hỗ trợ:

* Tìm sản phẩm theo mã hoặc mã danh mục; lọc nhanh theo các danh mục nổi bật.
* Mở chi tiết sản phẩm, ghi nhận sản phẩm đã xem để cập nhật gợi ý trong phiên.
* Thêm sản phẩm vào giỏ hàng và xem/xoá sản phẩm trong giỏ.

Ứng dụng đọc `data/processed/item_features_train.parquet`; cần hoàn tất bước tạo đặc trưng
sản phẩm trước khi chạy. Khi `models/sloppee_ranker.joblib` tồn tại, Sloppee tự nạp model
và chọn sẵn “🤖 Two-Stage ML (Co-visitation + LightGBM)”. Nếu chưa có artifact, giao diện
hiển thị hướng dẫn chạy notebook và chỉ bật các baseline.
Dữ liệu hiện có mã sản phẩm, danh mục và lượt tương tác, chưa có
tên/ảnh/giá bán thật. Vì vậy tên, hình minh hoạ và giá trên UI chỉ mang tính demo.

#### Kết nối kết quả mô hình

Artifact `models/sloppee_ranker.joblib` được tạo cục bộ bằng lệnh huấn luyện ở trên và không
được đẩy lên Git. Chọn “🤖 Two-Stage ML” để dùng lịch sử phiên hiện tại: tầng co-visitation
tạo ứng viên, LightGBM xếp hạng lại và hiển thị điểm ranker trên từng thẻ. **Lưu ý:** demo
hiện vẫn loại sản phẩm đã xem khỏi danh sách, khác với cách đánh giá ở bảng kết quả trên. Điểm này là thứ hạng tương đối, không phải xác suất mua hàng. Các lựa chọn
Baseline và Co-visitation vẫn dùng để đối chiếu.
