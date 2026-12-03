# Chương 5. Báo cáo: phân tích so sánh và thảo luận

Chương này tổng hợp các so sánh có kiểm soát ở Chương 1–4, rút ra những kết luận chung, và nêu rõ giới hạn của chúng.
Các con số trong chương lấy từ output của các notebook; một số bảng ghi thêm tên biến Python tương ứng.

## 5.1 Mục tiêu và dữ liệu

Đồ án yêu cầu áp dụng các kỹ thuật tiền xử lý cho hai dạng dữ liệu và **giải thích chúng bằng công cụ thống kê, so sánh có kiểm soát và thiết kế pipeline có thể dùng lại**.

| | Phần (a): dữ liệu bảng | Phần (b): dữ liệu văn bản |
|---|---|---|
| Tập dữ liệu | Hotel Booking Demand (Kaggle) | IMDB Movie Reviews (Hugging Face) |
| Quy mô | 119.390 dòng × 32 cột; sau làm sạch 119.210 × 29 | 25.000 train + 25.000 test; sau khử trùng 24.904 + 24.877 |
| Bài toán | Dự đoán booking bị huỷ (37,1% huỷ) | Phân loại cảm xúc (cân bằng 50/50) |
| Điều kiện đề | ≥ 10 thuộc tính, ≥ 10.000 dòng, có số và phân loại, ≥ 5% thiếu ở một cột | ≥ 10.000 mẫu, ≥ 2 nhãn |
| Đặc điểm nổi bật | `agent` thiếu 13,7%, `company` thiếu 94,3%; có cột lộ nhãn; 31.994 dòng trùng | 58,7% review có thẻ HTML; từ chỉ xuất hiện một lần chiếm 38% từ vựng |

Cả hai tập đều có **cạm bẫy ẩn** mà kỹ thuật tiền xử lý đơn thuần không tự phát hiện được (cột rò rỉ nhãn, dòng trùng giữa train và test, tên phim rò vào cross-validation). Phần lớn giá trị của đồ án nằm ở việc tìm ra chúng.

---

## 5.2 Phần (a): dữ liệu bảng

### 5.2.1 Chất lượng dữ liệu và cách chia tập

| Vấn đề | Phát hiện | Hệ quả đo được |
|---|---|---|
| Cột rò rỉ nhãn | `reservation_status` trùng khớp 100% với nhãn; `assigned_room_type`: đổi phòng thì chỉ huỷ 5,4%, không đổi thì huỷ 41,6% | Đã loại 3 cột (mục 1.4) |
| Dòng trùng | 31.994 bản sao (26,8%), phần lớn là booking theo đoàn | Chia ngẫu nhiên làm F1 cao ảo thêm **+0,021** (0,814 so với 0,793); phải chia theo nhóm (mục 2.0) |
| Cột còn nghi rò rỉ | `required_car_parking_spaces` > 0 thì không booking nào bị huỷ; `booking_changes`, `country` có thể được cập nhật sau khi đặt | Giữ lại; bỏ cả ba thì F1 giảm từ 0,794 còn 0,728 (mục 2.8) |
| Đa cộng tuyến | Tháng và tuần: $r = 0{,}995$ | Bỏ tuần; bỏ năm vì tương quan giả do cửa sổ thời gian (mục 1.8) |

### 5.2.2 Giá trị thiếu

Little's MCAR test (tự cài đặt, đã kiểm chứng trên dữ liệu mô phỏng) bác bỏ MCAR: $d^2 \approx 24.296$, $p \approx 0$, và kết luận không đổi trên mẫu con 2.000 dòng ($p \approx 10^{-68}$).
Dự đoán chỉ báo thiếu từ các biến khác cho AUC 0,986 (`agent`), 0,995 (`company`), 0,918 (`country`), tức **thiếu có quy luật (MAR) và có cấu trúc**.

So sánh các chiến lược điền khuyết (biến `imputation_results`, che 10% MCAR trên 10.000 dòng, 3 lần lặp):

| Chiến lược | NRMSE (↓) | Phương sai giữ lại | Thời gian (s) |
|---|---|---|---|
| **MICE** | **0,955 ± 0,025** | 0,908 | 0,45 |
| kNN (k = 10) | 0,966 ± 0,015 | 0,910 | 7,4 |
| Trung bình | 1,001 ± 0,028 | 0,896 | 0,02 |
| kNN (k = 5) | 1,007 ± 0,013 | 0,920 | 7,9 |
| Trung vị | 1,040 ± 0,031 | 0,904 | 0,02 |
| kNN (k = 3) | 1,060 ± 0,015 | 0,932 | 7,3 |
| Mode | 1,118 ± 0,033 | 0,921 | 0,02 |

**So sánh và lựa chọn.** MICE tốt nhất về sai số và nhanh. Tuy vậy mọi phương pháp đều có NRMSE gần 1, tức chỉ nhỉnh hơn việc đoán bằng trung bình một chút, vì các cột số gần như không tương quan nhau (VIF tối đa của phần số là 1,58).
kNN nhạy với $k$: $k = 3$ còn tệ hơn điền trung bình. Mode kém nhất với biến liên tục, và với biến phân loại độ chính xác của nó chỉ bằng đúng tỉ lệ của giá trị phổ biến nhất.
Hai cột thiếu thật (`agent`, `company`) **không** được điền bằng số, vì thiếu ở đó nghĩa là "không có đại lý/công ty", nên được gán hạng riêng.

### 5.2.3 Ngoại lai

| Phương pháp | Tỉ lệ ngoại lai | Đặc điểm |
|---|---|---|
| IQR (cột có IQR > 0) | 10,1% | Áp dụng cho cột có IQR = 0 sẽ gắn nhãn 25% booking: sai |
| Z-score ($\lvert z\rvert > 3$) | 19,7% | Giả định chuẩn bị vi phạm |
| Isolation Forest (c = 0,01 / 0,05 / 0,1) | 1% / 5% / 10% | Tỉ lệ do tham số quyết định |
| LOF (k = 10 / 20 / 50) | 4,05% / 3,74% / 3,77% | Ổn định theo $k$; bắt ngoại lai cục bộ |
| DBSCAN ($\varepsilon = 3{,}32$) | 1,0% | 4 cụm |

Độ chồng lấn Jaccard thấp: cao nhất giữa các cấu hình cùng họ (IForest 0,05 và 0,1: 0,50; LOF k = 10 và 20: 0,49), còn giữa các họ khác nhau hầu hết dưới 0,3.
Nghĩa là **các phương pháp không đồng ý về ai là ngoại lai**, vì chúng định nghĩa ngoại lai theo những cách khác nhau (toàn cục, cục bộ, theo mật độ).
KS test: loại ngoại lai theo IQR, Z-score hoặc IForest c = 0,1 làm thay đổi có ý nghĩa phân phối của 6–7 cột; LOF và DBSCAN không đổi cột nào.

Tác động lên mô hình (F1, CV theo nhóm): giữ nguyên **0,793**; loại theo Z-score **0,783**; loại theo IForest c = 0,05: 0,792. **Xoá ngoại lai không giúp, thậm chí gây hại.**
Quyết định: kẹp giá trị (winsorize) tại phân vị 99,9%. Hai bản ghi `adr` lỗi (−6,38 và 5400) nằm ở tập test, và chỉ cách kẹp mới tự sửa chúng khi dự đoán.

### 5.2.4 Chuẩn hoá

Kiểm định phân phối: **0/13 cột là phân phối chuẩn** (D'Agostino-Pearson, $p \approx 0$ ở cả 13 cột; Shapiro-Wilk trên mẫu 5.000 cũng bác bỏ).
Levene: thống kê $W$ của Min-Max, Z-score, Robust **giống hệt** dữ liệu chưa chuẩn hoá (bất biến affine, đã kiểm chứng trên cả 13 cột); chỉ Quantile Transform làm $W$ thay đổi. Vẫn hầu hết các cột bác bỏ đồng nhất phương sai giữa hai lớp.

F1 của Logistic Regression khi chỉ thay đổi cách chuẩn hoá (biến `scaler_model_impact`):

| Cách chuẩn hoá | F1 |
|---|---|
| **Quantile (normal)** | **0,7385** |
| Quantile (uniform) | 0,7322 |
| Theo từng cột (quy tắc Chương 1) | 0,7311 |
| Z-score | 0,7184 |
| Robust | 0,7184 |
| Không chuẩn hoá | 0,7181 |
| Min-Max | 0,7137 |

Các phép chuẩn hoá tuyến tính gần như không khác không chuẩn hoá. Chỉ phép phi tuyến (Quantile) tạo khác biệt (+0,020). Mô hình cây bất biến với mọi phép biến đổi đơn điệu.

### 5.2.5 Mã hoá biến phân loại

| Mã hoá | Chiều (phần phân loại) | VIF lớn nhất | F1 LogReg | F1 HistGB |
|---|---|---|---|---|
| One-Hot | 627 | ∞ | **0,748** | không đánh giá (ma trận quá lớn) |
| One-Hot (bỏ cột đầu) | 617 | ∞ | **0,748** | không đánh giá |
| Ordinal | 10 | 3,72 | 0,675 | 0,794 |
| Target (cross-fitting) | 10 | 2,26 | 0,714 | **0,796** |
| Binary (high) + One-Hot (low) | 57 | ∞ | 0,719 | 0,793 |
| Frequency | 10 | 4,25 | 0,728 | **0,796** |

One-Hot gây ma trận suy biến, và **bỏ cột đầu vẫn chưa đủ**, vì hạng hiếm của các cột `company`/`agent`/`country` tạo ra các cột chỉ báo trùng nhau.
Với mô hình tuyến tính, One-Hot tốt nhất và Ordinal kém nhất (áp đặt thứ tự giả). Với mô hình cây, các cách mã hoá ngang nhau (chênh lệch nhỏ hơn độ lệch chuẩn giữa các fold).
Rò rỉ nhãn của Target Encoding ở dữ liệu này nhỏ (chênh lệch train − validation 0,034 so với 0,030), vì hầu hết dòng thuộc các hạng lớn.

### 5.2.6 Lựa chọn và giảm chiều đặc trưng

F1 (CV 5-fold theo nhóm, HistGradientBoosting) theo số đặc trưng $k$ (biến `fs_results`):

| Phương pháp | k = 5 | k = 10 | k = 20 | k = 30 | k = 40 | Tất cả (53) |
|---|---|---|---|---|---|---|
| ANOVA F + χ² | 0,743 | 0,768 | 0,782 | 0,791 | 0,792 | 0,795 |
| Mutual Information | 0,606 | 0,769 | 0,790 | 0,789 | 0,793 | 0,795 |
| Random Forest | 0,681 | 0,746 | 0,788 | 0,791 | **0,797** | 0,795 |
| Gradient Boosting | 0,743 | **0,780** | 0,785 | 0,793 | 0,792 | 0,795 |
| PCA | 0,596 | 0,685 | 0,711 | 0,765 | 0,771 | 0,776 |

Theo quy tắc 1-SE, **Gradient Boosting với 30 đặc trưng** (F1 0,793) là lựa chọn gọn nhất không kém hơn mức tốt nhất quá một độ lệch chuẩn. RFECV tự chọn 29 đặc trưng (F1 0,791).
Bốn đặc trưng được mọi phương pháp xếp cao: `deposit_type_Non Refund`, `lead_time`, `country_te`, `agent_te`.
PCA kém nhất ở mọi $k$, vì nó chọn hướng phương sai lớn chứ không chọn hướng phân biệt lớp.

### 5.2.7 Mất cân bằng lớp (nâng cao)

Đánh giá trên tập test giữ nguyên phân phối gốc:

| Phương pháp | Precision | Recall | F1 | F1-macro | AUC-ROC |
|---|---|---|---|---|---|
| Không resample | 0,824 | 0,766 | 0,794 | 0,840 | **0,934** |
| SMOTE | 0,559 | 0,978 | 0,711 | 0,705 | 0,926 |
| ADASYN | 0,703 | 0,899 | 0,789 | 0,817 | 0,930 |
| Random Under-sampling | 0,770 | 0,845 | **0,806** | **0,841** | 0,934 |

AUC gần như không đổi: resample **không giúp mô hình phân biệt tốt hơn**, mà chỉ dịch ngưỡng quyết định (Recall tăng, Precision giảm). SMOTE kém nhất vì nội suy tạo giá trị không hợp lệ cho các cột One-Hot.
Làm sai thứ tự (SMOTE trước khi chia tập) cho F1 ảo **0,885**, so với 0,711 của cách đúng.

### 5.2.8 Kết quả cuối của phần (a)

| Cấu hình (đánh giá trên tập test) | F1 | AUC-ROC |
|---|---|---|
| HistGB, baseline (Ordinal, không tiền xử lý) | 0,7932 | 0,9333 |
| HistGB, pipeline đầy đủ, 53 đặc trưng | 0,7939 | 0,9337 |
| HistGB, pipeline đầy đủ, 30 đặc trưng | 0,7932 | 0,9332 |
| LogReg, tiền xử lý tối thiểu (Ordinal + Z-score) | 0,6839 | 0,8631 |
| **LogReg, pipeline đầy đủ** | **0,7576** | **0,9068** |

**Tiền xử lý gần như vô hình với mô hình cây** (chênh lệch nằm trong nhiễu) nhưng **quyết định** với mô hình tuyến tính: +0,074 F1 và +0,044 AUC.

**Độ nhạy với các cột còn nghi rò rỉ** (mục 2.8, biến `sensitivity_results`):

| Cột bị vô hiệu hoá | HistGB F1 | HistGB AUC | LogReg F1 | LogReg AUC |
|---|---|---|---|---|
| Không (giữ cả ba) | 0,7939 | 0,9337 | 0,7576 | 0,9068 |
| `required_car_parking_spaces` | 0,7820 | 0,9254 | 0,7422 | 0,8954 |
| `booking_changes` | 0,7866 | 0,9314 | 0,7548 | 0,9048 |
| `country` | 0,7449 | 0,8947 | 0,7239 | 0,8767 |
| **Cả ba** | **0,7278** | **0,8777** | **0,7126** | **0,8586** |

Nếu ba cột này được ghi nhận sau thời điểm đặt phòng, hiệu năng thực tế gần với F1 0,73 hơn là 0,79.

---

## 5.3 Phần (b): dữ liệu văn bản

### 5.3.1 EDA

| Phát hiện | Số liệu | Hệ quả |
|---|---|---|
| Độ dài không khác giữa các lớp | Mann-Whitney $p = 0{,}76$; rank-biserial $-0{,}002$ | Độ dài không phải đặc trưng hữu ích |
| Điểm `x/10` gắn chặt với nhãn | 6% review; 0–4 ở lớp tiêu cực, 7–10 ở lớp tích cực | Xoá số phải có điều kiện |
| Stop words mang thông tin | `no`, `nothing`, `wasn't` nghiêng về tiêu cực | Kiểm tra tác hại của việc bỏ stop words |
| Zipf | $s \approx 1{,}21$, $R^2 = 0{,}996$ (hạng 10–10.000); hapax = 38% từ vựng | OOV theo từ không thể bằng 0 |
| Heaps | $\beta = 0{,}59$ | Từ vựng tăng mãi theo dữ liệu |
| TTR | Spearman với độ dài −0,82; MATTR-50: 0,04 | Dùng MATTR để so sánh |

### 5.3.2 Chuẩn hoá văn bản

Bước 5 (bỏ ký tự đặc biệt và số) giảm từ vựng 66% (235.899 → 79.678); bước 3 và 4 (URL, mention, hashtag) gần như không tác động (≤ 0,5% review).
F1 (CV): thô 0,8925; chỉ bỏ HTML 0,8921; xoá số không điều kiện 0,8923; **pipeline có điều kiện 0,8938**. Độ lệch chuẩn giữa các fold là 0,0022, nên chênh lệch nằm trong khoảng nhiễu.

### 5.3.3 So sánh tokenization

| Chiến lược | Từ vựng | OOV token | OOV type | Độ dài (token/review) |
|---|---|---|---|---|
| Word (NLTK) | 100.724 | 1,14% | 47,0% | 268,2 |
| Word, tần suất ≥ 5 | 30.192 | 2,28% | 71,2% | 268,2 |
| Sentence | 298.614 | **97,2%** | 99,1% | 12,3 |
| Character | 139 | 0,00% | 13,7% | 1.303 |
| **Subword BPE (30k)** | 30.000 | **≈ 0,0004%** | 0,004% | 281,6 |

BPE đạt OOV gần bằng 0 mà chuỗi chỉ dài hơn tách theo từ 5%; tách theo câu vô dụng làm từ vựng; ký tự loại bỏ OOV nhưng làm chuỗi dài gấp 4,9 lần.
Gấp 20 lần dữ liệu train (5% → 100%) chỉ đưa OOV type của tách theo từ từ 80% xuống 47%.

### 5.3.4 Stop words, stemming, lemmatization

| Phương án | Từ vựng | F1 LogReg | F1 Naive Bayes |
|---|---|---|---|
| Giữ stop words | 79.678 | 0,8938 | 0,8404 |
| Bỏ stop words (NLTK) | 79.486 | 0,8936 | **0,8593** |
| Bỏ stop words, giữ phủ định | 79.520 | **0,8954** | 0,8590 |
| Porter | 56.221 | 0,8925 | — |
| Snowball | 49.400 | 0,8925 | — |
| WordNet (danh từ) | 72.097 | 0,8934 | — |
| WordNet (theo từ loại) | 69.610 | 0,8909 | — |

Bỏ stop words **không phải lúc nào cũng cải thiện**: giúp rõ cho Naive Bayes ($p = 4 \cdot 10^{-5}$), không ảnh hưởng Logistic Regression, và loại luôn các từ phủ định mang thông tin (stop words chỉ chiếm 0,67% từ vựng nhưng mang 4,45% thông tin tương hỗ).
Không phương pháp gộp từ nào cải thiện F1, dù Snowball giảm từ vựng 38%. Porter gộp sai `university`, `universe`, `universal` thành `univers`.

### 5.3.5 Vector hoá

| Biểu diễn | Chiều | Độ thưa | Cosine cùng/khác lớp | Silhouette | F1 LogReg |
|---|---|---|---|---|---|
| BoW | 46.858 | 99,70% | 0,536 / 0,531 | 0,007 | 0,8843 |
| TF-IDF 1-gram | 46.858 | 99,70% | 0,065 / 0,062 | 0,003 | 0,8938 |
| **TF-IDF 1–2-gram** | 429.668 | 99,93% | 0,023 / 0,022 | 0,001 | **0,8974** |
| TF-IDF 1–3-gram | 908.409 | 99,95% | 0,015 / 0,014 | 0,001 | 0,8956 |
| Word2Vec (trung bình, tự cài bằng PyTorch) | 100 | 0% | 0,936 / 0,931 | 0,058 | 0,8686 |

Silhouette gần 0 ở mọi biểu diễn, nhưng F1 vẫn khoảng 0,89: cảm xúc nằm ở một số ít chiều mà bộ phân loại tuyến tính tìm được, còn khoảng cách toàn cục bị từ về chủ đề lấn át.
Bigram giúp (+0,004), trigram không giúp thêm.

### 5.3.6 TF-IDF so với Sentence Transformer

| Cấu hình (test mẫu 4.000) | Accuracy | F1 |
|---|---|---|
| TF-IDF 1–2-gram, train 8.000 | 0,881 | 0,882 |
| TF-IDF 1–2-gram, train đầy đủ | **0,903** | **0,904** |
| Sentence Transformer (MiniLM), train 8.000 | 0,813 | 0,813 |

Sentence Transformer thua, dù nắm được từ đồng nghĩa (`great` và `wonderful`: cosine 0,657 so với 0,000 của TF-IDF). Mô hình đo độ giống về **chủ đề**, nên "I loved it" và "I hated it" có cosine 0,667. Thêm vào đó 40,5% review bị cắt ở 256 token.

### 5.3.7 Kết quả cuối của phần (b)

| Cấu hình (tập test) | Accuracy | F1 |
|---|---|---|
| Thô, TF-IDF 1-gram + LogReg | 0,8891 | 0,8895 |
| Pipeline cuối, TF-IDF 1-gram + LogReg | 0,8898 | 0,8902 |
| Thô, TF-IDF 1–2-gram + LogReg | 0,8953 | 0,8962 |
| Pipeline cuối, TF-IDF 1–2-gram + LogReg | 0,8929 | 0,8935 |
| Pipeline cuối, BoW + Naive Bayes | 0,8292 | 0,8197 |

Với Logistic Regression, pipeline cho kết quả **ngang** văn bản thô (chênh lệch ≤ 0,003), và với bigram còn kém nhẹ vì bỏ stop words phá cụm n-gram.

---

## 5.4 Thảo luận chung

### 5.4.1 Hiệu quả của tiền xử lý phụ thuộc vào mô hình phía sau

Đây là kết luận xuyên suốt nhất. Cùng một pipeline:
- **Mô hình cây** (HistGradientBoosting): F1 0,7932 → 0,7939, không đổi.
- **Mô hình tuyến tính** (Logistic Regression): F1 0,684 → 0,758.
- **Naive Bayes** hưởng lợi từ bỏ stop words (+0,019) nhưng Logistic Regression thì không.

Lý do: mô hình cây bất biến với phép biến đổi đơn điệu, tự xử lý giá trị thiếu và tự chia khoảng cho mã số. Mô hình tuyến tính cần dữ liệu được biến đổi để quan hệ gần tuyến tính. TF-IDF đã tự làm một phần việc của bước bỏ stop words.
Hệ quả thực tế: **không có kỹ thuật "luôn tốt"**; mọi lựa chọn phải được kiểm chứng với mô hình sẽ dùng.

### 5.4.2 Giả định thống kê bị vi phạm

| Kỹ thuật | Giả định | Thực tế | Hệ quả |
|---|---|---|---|
| Z-score cho ngoại lai | Phân phối chuẩn | 0/13 cột chuẩn; lệch phải, dồn ở 0 | Gắn nhãn 19,7% điểm, hại F1 khi loại |
| IQR | IQR > 0 | 8 cột có IQR = 0 | Gắn nhãn 25% booking nếu áp dụng máy móc |
| Little's MCAR test | Chuẩn nhiều chiều, biến liên tục | Cột đếm, mã ID | Chỉ mang tính gần đúng; kiểm chứng thêm bằng AUC của chỉ báo thiếu |
| Levene | — | Phương sai khác nhau giữa lớp là thật | Chuẩn hoá tuyến tính không sửa được |
| KS sau khi loại ngoại lai | Hai mẫu độc lập | Mẫu sau là tập con của mẫu trước | p-value chỉ mang tính tham khảo |
| Cross-validation | Mẫu độc lập | Dòng trùng (bảng), review cùng phim (văn bản) | Điểm CV cao ảo |
| Kiểm định t ghép cặp 5 fold | Các fold độc lập | Chia sẻ dữ liệu huấn luyện | Chỉ mang tính gợi ý |

### 5.4.3 p-value khi $n$ lớn

Với $n \approx 119.000$ (bảng) và 25.000 (văn bản), kiểm định có lực rất lớn và gần như mọi khác biệt đều "có ý nghĩa". Ví dụ MATTR giữa hai lớp có $p \approx 10^{-40}$ nhưng rank-biserial chỉ $-0{,}14$.
Đồ án vì vậy luôn báo cáo kèm **độ lớn hiệu ứng** (rank-biserial, Cramér's V, NRMSE, hiệu F1 so với độ lệch chuẩn giữa các fold) thay vì chỉ p-value.

### 5.4.4 Rò rỉ dữ liệu xuất hiện dưới nhiều dạng

| Dạng rò rỉ | Chỗ gặp | Đo được |
|---|---|---|
| Cột chứa thông tin tương lai | `reservation_status`, `assigned_room_type` | `reservation_status` cho độ chính xác 100% nếu giữ |
| Cột nghi cập nhật sau khi đặt | `required_car_parking_spaces`, `booking_changes`, `country` | Chênh tới 0,066 F1 (mục 2.8) |
| Dòng trùng giữa train và test | 31.994 dòng bảng; 123 review văn bản | +0,021 F1 ảo (bảng) |
| Rò rỉ nhãn khi mã hoá | Target Encoding không cross-fitting | Chênh lệch train − validation lớn hơn |
| Resample trước khi chia | SMOTE trước khi chia | F1 ảo 0,885 so với 0,711 |
| Rò rỉ theo nhóm (phim) | Review cùng phim ở hai fold CV | Naive Bayes: CV 0,859 so với test 0,820 |
| Fit tiền xử lý trên toàn bộ dữ liệu | Mọi bước "fit" | Phòng ngừa bằng `Pipeline` và chia tập trước |

### 5.4.5 Chi phí tính toán so với chất lượng

| Kỹ thuật | Chi phí | Lợi ích |
|---|---|---|
| MICE so với kNN | 0,45 s so với 7–8 s (10.000 dòng) | MICE tốt hơn |
| Lemmatization theo từ loại | ≈ 113 s (10 tiến trình) | Không cải thiện F1 |
| Word2Vec (PyTorch, CPU) | ≈ 16 phút | F1 0,869, kém TF-IDF (vài giây, F1 0,894) |
| Sentence Transformer | ≈ 4,5 phút cho 12.000 review | Kém TF-IDF (vài giây) |
| TF-IDF 1–3-gram | Số chiều gấp đôi 1–2-gram | Không cải thiện thêm |
| RFECV | ≈ 1,5 phút | Cho kết quả gần với quy tắc 1-SE |
| One-Hot đầy đủ | 627 cột, quá lớn để đánh giá với HistGB | Chỉ có lợi cho mô hình tuyến tính |

Mô hình đơn giản và rẻ thường **ngang hoặc tốt hơn** phương án đắt tiền hơn trên hai tập này.

### 5.4.6 Những kết quả phản trực giác

1. Xoá ngoại lai làm hại F1.
2. Bỏ stop words làm mất tín hiệu phủ định, và không cải thiện Logistic Regression.
3. Stemming và lemmatization không giúp; lemmatization theo từ loại còn kém hơn.
4. Silhouette gần 0 nhưng phân loại vẫn đạt F1 0,89.
5. Sentence Transformer hiện đại thua TF-IDF cổ điển.
6. Resample không cải thiện AUC.
7. Chuẩn hoá tuyến tính gần như không ảnh hưởng Logistic Regression, chỉ phép phi tuyến mới có tác dụng.

---

## 5.5 Hạn chế và nhận xét phê bình

- **Cột còn nghi rò rỉ:** `required_car_parking_spaces`, `booking_changes`, `country` được giữ trong kết quả chính vì không đủ bằng chứng để loại. Đây là hạn chế lớn nhất của phần (a); mục 2.8 cho thấy chênh lệch tới 0,066 F1.
- **Tính tất định:** chạy lại toàn bộ từ bản sao mới của repository cho cùng kết quả, trừ thời gian chạy. Word2Vec tự cài bằng PyTorch cho cùng loss và cùng danh sách từ lân cận giữa hai lần huấn luyện, F1 chỉ lệch ở chữ số thập phân thứ tư.
- **Mẫu con:** nhiều thí nghiệm nặng chạy trên mẫu con có seed cố định (10.000 dòng cho điền khuyết, 20.000 điểm duy nhất cho ngoại lai, 20.000 dòng cho chọn đặc trưng, 3.000–10.000 điểm cho trực quan hoá, 12.000 review cho Sentence Transformer). Kết quả có thể thay đổi với mẫu lớn hơn.
- **Thiếu MCAR nhân tạo:** thí nghiệm điền khuyết đo độ chính xác trên MCAR nhân tạo, trong khi thiếu thật là MAR và có cấu trúc. Điểm này được xử lý bằng cách không điền số cho `agent`, `company`.
- **Cross-validation lạc quan:** dòng trùng (đã xử lý bằng chia nhóm) và review cùng phim (chưa xử lý được vì không có mã phim) làm điểm CV cao hơn điểm thật. Chênh lệch giữa các phương án vẫn đáng tin hơn giá trị tuyệt đối.
- **Một vài mô hình đánh giá:** HistGradientBoosting, Logistic Regression, Naive Bayes, Linear SVM. Kết luận "tiền xử lý phụ thuộc mô hình" có thể thay đổi với mô hình khác (ví dụ mạng nơ-ron).
- **Một mô hình Sentence Transformer, không tinh chỉnh:** kết luận không áp dụng cho các mô hình lớn hơn hoặc đã tinh chỉnh trên nhãn cảm xúc.
- **Thư viện ngoài danh sách:** UMAP, tokenizers, sentence-transformers, wordcloud, kagglehub, datasets là các thư viện đề bài nêu tên (kỹ thuật hoặc thư viện) hoặc cần để tải dữ liệu. Little's MCAR test, Binary Encoding và Word2Vec được tự cài đặt, chỉ dùng thư viện được phép.
- **Kiểm định ghép cặp trên 5 fold** chỉ mang tính gợi ý.
- **Không thử lại nhiều seed** cho toàn bộ chuỗi thí nghiệm (chỉ điền khuyết lặp 3 lần); khoảng tin cậy dựa trên độ lệch chuẩn giữa các fold.
- **Thời gian chạy:** trên CPU 16 nhân, notebook Chương 2 chạy khoảng 17–29 phút và Chương 4 khoảng 39 phút, tuỳ tải của máy. Book hiển thị output đã lưu sẵn.

---

## 5.6 Bài học và đề xuất cho bài toán thực tế

1. **Tìm rò rỉ trước, tối ưu sau.** Hỏi "thông tin này có tồn tại tại thời điểm dự đoán không?" cho từng cột, và kiểm tra trùng lặp giữa các tập. Chi phí rất thấp, trong khi tác động lên con số báo cáo có thể rất lớn (0,711 so với 0,885 khi resample sai thứ tự; 100% độ chính xác ảo nếu giữ cột lộ nhãn).
2. **Chia tập trước, đặt mọi bước học tham số vào `Pipeline`.** Chia theo nhóm khi có dòng trùng hoặc nhóm tự nhiên (phim, khách hàng).
3. **Hiểu cơ chế thiếu dữ liệu trước khi điền.** Thiếu có cấu trúc (không áp dụng) nên giữ thành một hạng riêng thay vì điền một giá trị giả.
4. **Đừng xoá ngoại lai máy móc.** Kẹp giá trị (winsorize) hoặc giữ nguyên, rồi kiểm chứng bằng mô hình.
5. **Chọn tiền xử lý theo mô hình.** Mô hình cây cần rất ít; mô hình tuyến tính được lợi từ Quantile Transform và One-Hot.
6. **Với văn bản, bắt đầu với TF-IDF 1–2-gram và Logistic Regression**, rồi mới đến phương án phức tạp. Giữ từ phủ định, giữ stop words nếu dùng n-gram. Dùng BPE khi cần OOV bằng 0.
7. **Báo cáo độ lớn hiệu ứng cùng p-value**, và so sánh với độ dao động giữa các fold.
8. **Giữ một tập test chạm đúng một lần**, sau mọi quyết định.

---

## 5.7 Tài liệu tham khảo

- Antonio, N., de Almeida, A., & Nunes, L. (2019). Hotel booking demand datasets. *Data in Brief*, 22, 41–49.
- Maas, A. L., et al. (2011). Learning word vectors for sentiment analysis. *ACL*.
- Rubin, D. B. (1976). Inference and missing data. *Biometrika*, 63(3), 581–592.
- Little, R. J. A. (1988). A test of missing completely at random for multivariate data with missing values. *JASA*, 83(404), 1198–1202.
- van Buuren, S., & Groothuis-Oudshoorn, K. (2011). mice: Multivariate imputation by chained equations in R. *Journal of Statistical Software*, 45(3).
- Tukey, J. W. (1977). *Exploratory Data Analysis*. Addison-Wesley.
- Liu, F. T., Ting, K. M., & Zhou, Z.-H. (2008). Isolation forest. *ICDM*.
- Breunig, M. M., et al. (2000). LOF: Identifying density-based local outliers. *SIGMOD*.
- Ester, M., et al. (1996). A density-based algorithm for discovering clusters in large spatial databases with noise. *KDD*.
- Shapiro, S. S., & Wilk, M. B. (1965). An analysis of variance test for normality. *Biometrika*, 52, 591–611.
- D'Agostino, R., & Pearson, E. S. (1973). Tests for departure from normality. *Biometrika*, 60, 613–622.
- Brown, M. B., & Forsythe, A. B. (1974). Robust tests for the equality of variances. *JASA*, 69, 364–367.
- Bergsma, W. (2013). A bias-correction for Cramér's V and Tschuprow's T. *Journal of the Korean Statistical Society*, 42, 323–328.
- Chawla, N. V., et al. (2002). SMOTE: Synthetic minority over-sampling technique. *JAIR*, 16, 321–357.
- He, H., et al. (2008). ADASYN: Adaptive synthetic sampling approach for imbalanced learning. *IJCNN*.
- van der Maaten, L., & Hinton, G. (2008). Visualizing data using t-SNE. *JMLR*, 9, 2579–2605.
- McInnes, L., Healy, J., & Melville, J. (2018). UMAP: Uniform manifold approximation and projection. *arXiv:1802.03426*.
- Zipf, G. K. (1949). *Human Behavior and the Principle of Least Effort*. Addison-Wesley.
- Heaps, H. S. (1978). *Information Retrieval: Computational and Theoretical Aspects*. Academic Press.
- Covington, M. A., & McFall, J. D. (2010). Cutting the Gordian knot: The moving-average type–token ratio (MATTR). *Journal of Quantitative Linguistics*, 17(2), 94–100.
- Porter, M. F. (1980). An algorithm for suffix stripping. *Program*, 14(3), 130–137.
- Sennrich, R., Haddow, B., & Birch, A. (2016). Neural machine translation of rare words with subword units. *ACL*.
- Mikolov, T., et al. (2013). Efficient estimation of word representations in vector space. *arXiv:1301.3781*.
- Reimers, N., & Gurevych, I. (2019). Sentence-BERT: Sentence embeddings using Siamese BERT-networks. *EMNLP*.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine learning in Python. *JMLR*, 12, 2825–2830.
