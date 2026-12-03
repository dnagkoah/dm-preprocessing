# Đồ án Tiền xử lý dữ liệu — Data Mining and Applications

- **Sinh viên:** Nguyễn Hoàng Đăng Khoa
- **MSSV:** 24127187
- **Cuốn book đã xuất bản:** <https://dnagkoah.github.io/dm-preprocessing/>
- **Đề bài:** <https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/>

## Tập dữ liệu

| Phần | Dạng | Tập dữ liệu | Quy mô | Nguồn |
|---|---|---|---|---|
| (a) | Bảng | Hotel Booking Demand | 119.390 dòng × 32 cột, nhãn `is_canceled`; cột `agent` thiếu 13,7%, `company` thiếu 94,3% | [Kaggle](https://www.kaggle.com/datasets/jessemostipak/hotel-booking-demand) |
| (b) | Văn bản | IMDB Movie Reviews | 50.000 review (25k train / 25k test), 2 nhãn cân bằng | [Hugging Face](https://huggingface.co/datasets/stanfordnlp/imdb) |

Dữ liệu thô **không** được đưa vào repository. Notebook tự tải dữ liệu bằng `kagglehub` và `datasets`; không cần tài khoản Kaggle hay Hugging Face.

## Cấu trúc

```text
├── README.md
├── requirements.txt              # phiên bản cụ thể của các thư viện
├── .github/workflows/deploy.yml  # build và xuất bản book lên GitHub Pages
├── book/                         # nguồn của Jupyter Book
│   ├── myst.yml                  # cấu hình book và mục lục
│   ├── index.md
│   ├── hotel_data.py             # tải và làm sạch dữ liệu bảng
│   ├── prep_utils.py             # Little's MCAR, Binary/Frequency Encoder, VIF, Cramér's V
│   ├── word2vec_torch.py         # Word2Vec skip-gram tự cài bằng PyTorch
│   ├── 01_EDA_tabular.ipynb
│   ├── 02_preprocessing_tabular.ipynb
│   ├── 03_EDA_text.ipynb
│   ├── 04_preprocessing_text.ipynb
│   └── report.md
└── data/
    ├── raw/                      # dữ liệu tải về (không commit)
    └── processed/                # dữ liệu sau tiền xử lý (không commit)
```

## Cài đặt môi trường

Yêu cầu: Python 3.12, Node.js ≥ 22 (để build book).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    |    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Chạy notebook và build book

1. Chạy lần lượt các notebook trong `book/` (Restart & Run All) để sinh kết quả.
2. Build book:

```bash
cd book
jupyter-book build --html        # kết quả ở book/_build/html
jupyter-book start               # hoặc xem trực tiếp tại http://localhost:3000
```

Thời gian chạy tham khảo trên CPU 16 nhân, không GPU: Chương 1 khoảng 2 phút, Chương 2 khoảng 17–29 phút, Chương 3 khoảng 1–2 phút, Chương 4 khoảng 39 phút (gồm khoảng 16 phút huấn luyện Word2Vec và 4,5 phút mã hoá Sentence Transformer ở lần chạy đầu; embedding sau đó được lưu đệm trong `data/processed/`).
Lần chạy đầu cần Internet để tải dữ liệu (Kaggle, Hugging Face) và mô hình `all-MiniLM-L6-v2`.

Notebook được commit kèm output. Khi push lên nhánh `main`, GitHub Actions build HTML từ các output này và xuất bản lên GitHub Pages; CI không chạy lại notebook.
