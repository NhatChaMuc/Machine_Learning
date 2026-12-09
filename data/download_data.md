# Hướng dẫn tải dữ liệu (Retailrocket Recommender System Dataset)

> **Lưu ý:** Không đưa các file dữ liệu lớn (`.csv`) lên Git. Thư mục `data/raw/` đã được cấu hình trong `.gitignore`.

## 1. Tải thủ công từ Kaggle

1. Truy cập trang dataset: [Kaggle - Retailrocket Ecommerce Dataset](https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset)
2. Tải file `archive.zip`.
3. Giải nén toàn bộ vào thư mục `data/raw/` sao cho có đủ 4 file sau:
   - `data/raw/events.csv`
   - `data/raw/item_properties_part1.csv`
   - `data/raw/item_properties_part2.csv`
   - `data/raw/category_tree.csv`

## 2. Tải bằng Kaggle CLI (tuỳ chọn)

```bash
kaggle datasets download -d retailrocket/ecommerce-dataset -p data/raw --unzip
```
