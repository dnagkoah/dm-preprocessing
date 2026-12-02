# Tiền xử lý dữ liệu — Data Mining and Applications

Đồ án cá nhân môn Khai thác dữ liệu và ứng dụng, HCMUS.

| Phần | Dạng dữ liệu | Tập dữ liệu |
|---|---|---|
| (a) | Dữ liệu bảng | [Hotel Booking Demand](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| (b) | Dữ liệu văn bản | [IMDB 50K Movie Reviews](https://huggingface.co/datasets/stanfordnlp/imdb) |

## Cấu trúc cuốn book

1. **EDA dữ liệu bảng**: kiểm định phân phối, tương quan, cơ chế thiếu dữ liệu.
2. **Tiền xử lý dữ liệu bảng**: điền khuyết, ngoại lai, chuẩn hoá, mã hoá, chọn đặc trưng, mất cân bằng lớp.
3. **EDA dữ liệu văn bản**: độ dài văn bản, từ vựng, định luật Zipf.
4. **Tiền xử lý dữ liệu văn bản**: chuẩn hoá, tokenization, stop words, stemming/lemmatization, vector hoá.
5. **Báo cáo**: phân tích so sánh và thảo luận kết quả.

## Cách đọc

- Mỗi kỹ thuật được trình bày theo ba phần: **lý thuyết và công thức**, **cài đặt**, **phân tích kết quả**. Mọi con số được in ra từ biến Python trong notebook.
- Các so sánh dùng cùng dữ liệu, cùng cách chia và cùng mô hình đánh giá. Điểm F1 trong các chương dùng cách chia theo nhóm (bảng) hoặc cross-validation trên train (văn bản). Tập test chỉ dùng một lần ở cuối mỗi phần.
- Chương 5 tổng hợp các bảng so sánh, thảo luận chung, hạn chế và bài học.
- Mã nguồn, hướng dẫn cài đặt và build: <https://github.com/dnagkoah/dm-preprocessing>.

## Thư viện sử dụng

Hầu hết thư viện thuộc danh sách đề bài cho phép: numpy, pandas, matplotlib, seaborn, scikit-learn, scipy, statsmodels, nltk, missingno, imbalanced-learn, và thư viện tải dữ liệu (`kagglehub`, `datasets`).
Một số kỹ thuật do đề bài nêu tên cần thư viện ngoài danh sách. Chúng được dùng và ghi chú ở đây:

| Thư viện | Dùng cho | Lý do |
|---|---|---|
| `umap-learn` | UMAP (mục 2.5) | Đề nêu UMAP cho dữ liệu lớn |
| `tokenizers` | BPE (mục 4.2) | Đề nêu thư viện này |
| `gensim` | Word2Vec (mục 4.5) | Đề yêu cầu Word2Vec huấn luyện trên tập dữ liệu |
| `sentence-transformers`, `torch` | Sentence Transformer (mục 4.6) | Đề nêu thư viện này |
| `wordcloud` | Word cloud (mục 3.3) | Đề yêu cầu vẽ word cloud |

Hai kỹ thuật **không có trong thư viện được phép** nên được **tự cài đặt** trong `book/prep_utils.py` và có kiểm tra: **Little's MCAR test** và **Binary Encoding** (cùng Frequency Encoder, Cramér's V, VIF).
