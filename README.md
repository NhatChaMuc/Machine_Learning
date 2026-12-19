# ML12: Hệ thống Gợi ý Sản phẩm theo Phiên Truy cập cho Khách Ẩn danh

*(Session-Based Product Recommendation for Anonymous Shoppers)*

## 1. Giới thiệu bài toán

Phần lớn người dùng truy cập trang thương mại điện tử không đăng nhập và chỉ ghé thăm trong một phiên ngắn (71% khách trong dữ liệu chỉ có 1 sự kiện). Dự án này xây dựng **hệ thống gợi ý hai tầng (Two-stage)** nhằm dự đoán sản phẩm tiếp theo mà khách hàng sẽ tương tác ngay trong phiên hiện tại, sử dụng dữ liệu phản hồi ngầm (xem, thêm vào giỏ, mua hàng) và đánh giá nghiêm ngặt theo trình tự thời gian.

* **Đầu vào:** Chuỗi sản phẩm đã xem hoặc thêm giỏ trong phiên hiện tại.

* **Đầu ra:** Top 20 sản phẩm gợi ý kèm điểm số và lý do gợi ý (ví dụ: *"Thường được xem cùng..."*).

* **Chỉ số đánh giá chính:** `Recall@20` và `MRR@20` (hoặc `NDCG@20`), kèm độ bao phủ danh mục (Coverage), tỷ lệ gợi ý sản phẩm mới/đuôi dài và độ trễ phản hồi (< 300 ms).

## 2. Kiến trúc hệ thống & Thuật toán sử dụng

Do đặc thù thương mại điện tử có đa số khách vãng lai (71% khách chỉ có 1 sự kiện) và tập sản phẩm lớn (~235.000 sản phẩm), hệ thống áp dụng **kiến trúc gợi ý hai tầng (Two-stage Recommender System)** nhằm cân bằng giữa **độ phủ ứng viên**, **độ chính xác xếp hạng** và **tốc độ phản hồi thời gian thực (< 300 ms)**.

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
* **Category / Content Fallback (Xử lý Cold-start):** Giải quyết ~9,5% sản phẩm mới chưa xuất hiện trong tập huấn luyện bằng cây danh mục (`category_tree.csv`) và thuộc tính sản phẩm tại thời điểm gần nhất.

### 2.3. Tầng 2: Xếp hạng lại (Re-ranking — Top 20 sản phẩm)
Mục tiêu của Tầng 2 là sắp xếp lại 50–100 ứng viên từ Tầng 1 để đưa sản phẩm đúng lên vị trí cao nhất, tối ưu `MRR@20` / `NDCG@20`:
* **LightGBM Ranker (`LGBMRanker` với `objective="lambdarank"`):** Mô hình chính cho Tầng 2 (có thể đối chiếu với `LGBMClassifier`). Mô hình kết hợp đa nhóm đặc trưng:
  * *Đặc trưng sản phẩm:* Độ phổ biến 7 ngày, tỷ lệ thêm giỏ, danh mục, tuổi sản phẩm.
  * *Đặc trưng cặp (phiên – ứng viên):* Điểm co-visitation, độ tương đồng Item2Vec, trạng thái cùng danh mục.
  * *Đặc trưng phiên:* Độ dài phiên, số lượng danh mục đã xem, đã có hành vi thêm giỏ hàng hay chưa.
* *(Tùy chọn mở rộng)* **GRU4Rec nhỏ:** Mạng hồi quy (RNN/GRU) học trực tiếp chuỗi thứ tự sự kiện để so sánh với mô hình cây quyết định.

## 3. Dataset sử dụng

* **Tên dataset:** Retailrocket Recommender System Dataset (Phiên bản 2)

* **Nguồn tải:** [Kaggle - Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)

* **Giấy phép:** CC BY-NC-SA 4.0 (Phi thương mại, ghi nguồn).

* **Lưu ý:** Không đưa các file dữ liệu lớn (`.csv`) lên Git. Vui lòng chạy script hoặc làm theo hướng dẫn trong thư mục `data/` để tải dữ liệu về máy cục bộ.

## 4. Cấu trúc thư mục dự án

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
    * Khi tạo tập huấn luyện Tầng 2 (LightGBM), lấy mẫu khoảng **50.000 phiên** và giữ **50 ứng viên/phiên** để tránh tràn RAM.
* **Chạy trên Google Colab (Khuyến nghị khi train nặng hoặc đồng bộ nhóm):**
  * Nên dùng **Google Colab** (hoặc Kaggle Notebook) nếu muốn: (1) huấn luyện trên toàn bộ tập ứng viên không lấy mẫu, (2) thử nghiệm mô hình Deep Learning tùy chọn **GRU4Rec** (cần GPU T4 miễn phí), hoặc (3) đảm bảo môi trường chạy đồng nhất giữa các thành viên.
  * **Quy trình khuyến nghị khi dùng Colab:** Tải dataset trực tiếp trên Colab (qua Kaggle API hoặc Google Drive), chạy các notebook `01_eda.ipynb` – `04_error_analysis.ipynb`, lưu các file model/artifact nhẹ (`.pkl`, `.txt`, `.model`) vào thư mục `models/` để phục vụ chạy demo Streamlit ở local.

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

### Bước 4: Chạy giao diện Sloppee

```
streamlit run app/app.py

```

Mở URL được Streamlit hiển thị (mặc định `http://localhost:8501`). Giao diện hiện hỗ trợ:

* Tìm sản phẩm theo mã hoặc mã danh mục; lọc nhanh theo các danh mục nổi bật.
* Mở chi tiết sản phẩm, ghi nhận sản phẩm đã xem để cập nhật gợi ý trong phiên.
* Thêm sản phẩm vào giỏ hàng và xem/xoá sản phẩm trong giỏ.

Ứng dụng đọc `data/processed/item_features_train.parquet`; cần hoàn tất bước tạo đặc trưng
sản phẩm trước khi chạy. Dữ liệu hiện có mã sản phẩm, danh mục và lượt tương tác, chưa có
tên/ảnh/giá bán thật. Vì vậy tên, hình minh hoạ và giá trên UI chỉ mang tính demo.

#### Kết nối kết quả mô hình

UI có điểm tích hợp qua `recommend_products()` trong `app/app.py`. Khi có mô hình,
truyền đối tượng có phương thức `recommend(session_items, top_k)` và kết quả dạng
`[(itemid, score), ...]`; ứng dụng sẽ ghép mã sản phẩm với catalog, giữ thứ tự xếp hạng
và hiển thị điểm model trên thẻ gợi ý. Đầu vào `session_items` lấy từ lịch sử xem của
phiên hiện tại.

Hiện chưa có mô hình đã huấn luyện hoặc artifact trong `models/`. Sloppee hiển thị rõ trạng
thái này trên trang và tạm xếp hạng theo danh mục gần nhất cùng độ phổ biến; đây chưa phải là
dự đoán từ model. Khi tích hợp mô hình thật, kết quả sẽ được đưa vào cùng khu vực gợi ý.
