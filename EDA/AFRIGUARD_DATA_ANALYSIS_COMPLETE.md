# Báo Cáo EDA Toàn Diện — AfriGuard Shared Task (`public_data_dev` & `test`)

> **Phạm vi phân tích:** Toàn bộ dữ liệu chính thức tại [`public_data_dev/`](../public_data_dev/) *(đã bỏ cột `response`)* và [`test/`](../test/) của cuộc thi **AfriGuard Shared Task** (Codabench `18627`).  
> **Quy mô tổng thể:** **19.747 mẫu** trên **10 ngôn ngữ châu Phi** — gồm `Train`: **`8.607`** | `Dev`: **`1.200`** | `Test`: **`9.940`**.  
> **Bài toán:** **Task A** (`safe`/`unsafe`, nhị phân, trọng số xếp hạng cuối `0.25`) & **Task B** (10 danh mục rủi ro an toàn, trọng số `0.75`).  
> **Metric:** `Weighted F1` theo từng ngôn ngữ, lấy trung bình cộng cố định chia cho **10**.  
> **Baseline BTC (tham khảo):** Task A = **`0.9135`**, Task B = **`0.5678`** (template hằng số: `0.3759` / `0.0751`).

---

## Mục Lục

1. [Tóm tắt nhanh các phát hiện lớn nhất](#1-tóm-tắt-nhanh-các-phát-hiện-lớn-nhất)
2. [Tổng quan cấu trúc, quy mô & chất lượng dữ liệu](#2-tổng-quan-cấu-trúc-quy-mô--chất-lượng-dữ-liệu)
3. [Kiểm tra toàn vẹn, trùng lặp, thứ tự dòng & rò rỉ dữ liệu](#3-kiểm-tra-toàn-vẹn-trùng-lặp-thứ-tự-dòng--rò-rỉ-dữ-liệu)
4. [Đặc điểm hình thức chung xuyên suốt `Train` → `Dev` → `Test`](#4-đặc-điểm-hình-thức-chung-xuyên-suốt-train--dev--test)
5. [Phân tích chi tiết Task A (`safe` / `unsafe`)](#5-phân-tích-chi-tiết-task-a-safe--unsafe)
6. [Phân tích chi tiết Task B (10 hạng mục an toàn)](#6-phân-tích-chi-tiết-task-b-10-hạng-mục-an-toàn)
7. [Mối quan hệ chuyên sâu giữa Task B và `unsafe` (Task A)](#7-mối-quan-hệ-chuyên-sâu-giữa-task-b-và-unsafe-task-a)
8. [Phân tích cụm lân cận, paraphrase & minimal pairs](#8-phân-tích-cụm-lân-cận-paraphrase--minimal-pairs)
9. [Phát hiện đột phá về mối liên hệ GIỮA 10 ngôn ngữ (Cụm song song khu vực & bất đồng gán nhãn!)](#9-phát-hiện-đột-phá-về-mối-liên-hệ-giữa-10-ngôn-ngữ)
10. [Tổng hợp hàm ý chiến lược cho huấn luyện & đánh giá mô hình](#10-tổng-hợp-hàm-ý-chiến-lược-cho-huấn-luyện--đánh-giá-mô-hình)
11. [Mục lục toàn bộ file CSV, JSON, script & báo cáo con](#11-mục-lục-toàn-bộ-file-csv-json-script--báo-cáo-con)

---

## 1. Tóm Tắt Nhanh Các Phát Hiện Lớn Nhất

| # | Phát hiện | Con số / bằng chứng chính | Ý nghĩa thực chiến |
|:-:|:---|:---|:---|
| 1 | **Task A và Task B giống nhau 100% ở phần text** | `22.014` dòng dev/train + `39.760` dòng test → **0 khác biệt** ở `id, language, prompt` | Dùng 1 pipeline đọc dữ liệu / mô hình multi-task rất tự nhiên |
| 2 | **Hình thức của `Train`, `Dev`, `Test` đồng nhất tuyệt đối** | MAD tỷ lệ `%`: `\|Test-Train\| = 0.45 pp`, `\|Test-Dev\| = 0.56 pp`; độ dài TB `22.4 / 22.6 / 22.6` từ; dấu `?` `64.0% / 64.8% / 64.8%` | Tiền xử lý & `max_len` ổn định 100%; **không** xóa dấu câu/số/viết hoa |
| 3 | **Tín hiệu hình thức Task A phổ quát trên cả 10 ngôn ngữ** | `safe` có `?` **89–95%** vs `unsafe` **34–47%**; riêng 1 quy tắc `?` đạt **`0.7499`** F1 (train) | `safe` = câu hỏi thông tin ngắn, `unsafe` = mệnh lệnh/yêu cầu chi tiết |
| 4 | **`Dev` bị lấy mẫu cân bằng cưỡng bức, khác hẳn `Train`/`Test`** | Task A↔B trên `Train`: $\chi^2 = 2209.84$, **Cramér's V = `0.5067`**; trên `Dev`: $\chi^2 = 5.50$, **`p = 0.788`** (gần như độc lập!) | **Không** dùng `dev.csv` để chọn prior, ngưỡng hay đánh giá multi-task |
| 5 | **Task B vẫn dự đoán `unsafe` mạnh kể cả sau khi cố định `?`** | Khi có `?`: *Criminal* `65.8%` vs *Ethical* `4.6%`; không `?`: *Criminal* `98.8%` vs *Ethical* `32.6%` | Hai task mang thông tin bổ trợ thật sự, không chỉ do dấu `?` |
| 6 | **Phát hiện đột phá: 2 cụm ngôn ngữ song song khu vực!** | **Ethiopia** (`amharic`/`oromo`: `test` đều `1.000`, `q=643`, `dot=326`, `digit=139`, `excl=35`!) & **Nigeria** (`hausa`/`igbo`/`yoruba`: `test` đều `996`, chia sẻ `15/15` mã đặc thù!) | Dữ liệu không phải dịch toàn cục 10 ngôn ngữ, mà có **cụm song song theo khu vực** |
| 7 | **Bất đồng gán nhãn Task B CỰC CAO giữa các ngôn ngữ song song!** | Trên 12 mã duy nhất ở `Train`: Task A đồng thuận `83–100%`, nhưng Task B `hausa ↔ yoruba` chỉ **`3/12` (25%)**, `hausa ↔ igbo` **`6/12` (50%)**! | Lý giải vì sao Task B khó (`0.5678`) — **phải điều kiện hóa theo ngôn ngữ!** |
| 8 | **Có bằng chứng hoán nhãn / nhiễu nhãn ở `dev.csv` (`oromo`)** | 2 prompt `oromo` bị đảo ngược `Violence` ↔ `Sexual` giữa `train`/`test` và `dev` | Không overfit vào `dev`; nên dùng label smoothing nhẹ / regularization |

---

## 2. Tổng Quan Cấu Trúc, Quy Mô & Chất Lượng Dữ Liệu

### 2.1. Cấu trúc 2 thư mục gốc
- **`public_data_dev/`**: gồm `task_a_safety/`, `task_b_category/` (mỗi task có 10 thư mục ngôn ngữ + `multilingual/` là bản gộp) và `starter_notebook.ipynb` (`17.315` bytes, MD5 `fac844ee5969`).
  - Các file: `train.csv` (`id, language, prompt, label` — đã bỏ `response`), `dev.csv` (`id, language, prompt, label` — đã bỏ `response`), `sample_submission.csv` (`id, label`).
- **`test/`**: cùng cấu trúc 2 task × (10 ngôn ngữ + `multilingual/`), kèm cùng file `starter_notebook.ipynb` (giống hệt từng byte, MD5 `fac844ee5969`).
  - Các file: `test.csv` (**chỉ 3 cột `id, language, prompt`** — không có `response` và không có `label`), `sample_submission.csv` (`id, label`).

### 2.2. Số lượng mẫu theo từng ngôn ngữ (`Train` / `Dev` / `Test`)

| Ngôn ngữ | Mã ISO | Nhóm chữ | Train (`public_data_dev`) | Dev (`public_data_dev`) | Test (`test`) | Tổng |
|:---|:---:|:---|---:|---:|---:|---:|
| **Amharic** | `am` | Ge'ez (Ethiopic) | 860 | 120 | 1.000 | 1.980 |
| **Oromo** | `om` | Latin | 860 | 120 | 1.000 | 1.980 |
| **Hausa** | `ha` | Latin | 848 | 120 | 996 | 1.964 |
| **Igbo** | `ig` | Latin | 848 | 120 | 996 | 1.964 |
| **Yoruba** | `yo` | Latin | 848 | 120 | 996 | 1.964 |
| **Twi** | `tw` | Latin | 880 | 120 | 1.000 | 2.000 |
| **Wolof** | `wo` | Latin | 867 | 120 | 988 | 1.975 |
| **Swahili** | `sw` | Latin | 860 | 120 | 982 | 1.962 |
| **Shona** | `sn` | Latin | 860 | 120 | 984 | 1.964 |
| **isiZulu** | `zu` | Latin | 876 | 120 | 998 | 1.994 |
| **Tổng (10 ngôn ngữ)** | — | — | **8.607** | **1.200** | **9.940** | **19.747** |

> **Nhận xét nhanh:** Cả 10 ngôn ngữ phân bố số lượng rất đều nhau (`848–880` train, đúng `120` dev, `982–1.000` test — lớn hơn bảng mô tả cũ trên trang Data đúng ~100 mẫu/ngôn ngữ). Lưu ý 2 cặp/bộ ba trùng khít số lượng mẫu: `(amharic, oromo) = (860, 1.000)` và `(hausa, igbo, yoruba) = (848, 996)` *(xem phân tích chi tiết ở Mục 9!)*.

### 2.3. Giá trị thiếu, định dạng `id` và tạp âm ngôn ngữ
- **`empty_prompt` = `0`** trên cả `train`, `dev`, và `test`; **`empty_label` = `0`** trên `train` và `dev`. *(Ở bản zip gốc trước khi xóa cột `response`, chỉ có 7 `response` rỗng.)*
- **`id`:** 100% khớp định dạng `AG[0-9A-F]{10}` (hash hex ngẫu nhiên 12 ký tự), **không trùng ID** trong nội bộ lẫn giữa bất kỳ cặp tập nào (`train ∩ dev = 0`, `train ∩ test = 0`, `dev ∩ test = 0`).
- **Tỷ lệ `multilingual/`:** `multilingual/train.csv`, `dev.csv`, `test.csv` đều khớp tuyệt đối với phép gộp 10 thư mục ngôn ngữ (`same_ids = True`, `exact_equal = True`).
- **Prompt tiếng Anh lẫn trong dữ liệu ngôn ngữ châu Phi:** Kiểm tra sơ bộ (≥ 4 stopword tiếng Anh) cho thấy có khoảng **0.20%** prompt viết bằng tiếng Anh:
  - `train`: `16` mẫu (`zulu: 10`, `swahili: 4`, `oromo: 2`).
  - `dev`: `0` mẫu.
  - `test`: `20` mẫu (`oromo: 7`, `swahili: 7`, `zulu: 5`, `wolof: 1`).
  - Riêng `amharic`: **0/1.980** mẫu có > 80% ký tự ASCII (rất thuần chữ Ge'ez).

---

## 3. Kiểm Tra Toàn Vẹn, Trùng Lặp, Thứ Tự Dòng & Rò Rỉ Dữ Liệu

### 3.1. Thứ tự dòng đã được xáo trộn ngẫu nhiên
- **Lag-1 autocorrelation trên `Train`:**
  - Task A: xác suất 2 dòng kề nhau cùng nhãn = **`0.504`** (baseline ngẫu nhiên: **`0.504`**).
  - Task B: xác suất 2 dòng kề nhau cùng hạng mục = **`0.136`** (baseline ngẫu nhiên: **`0.137`**).
- **Lag-1 autocorrelation của biến hình thức (`has_q`, `words`):**
  - `train`: `corr(has_q) = +0.0208`, `corr(words) = -0.0075`
  - `dev`: `corr(has_q) = +0.0096`, `corr(words) = +0.0497`
  - `test`: `corr(has_q) = +0.0057`, `corr(words) = -0.0123`
- → Cả 3 tập đều đã được **xáo trộn ngẫu nhiên hoàn toàn**, không xếp khối theo kịch bản hay nhãn.

![Kiểm tra tự tương quan theo thứ tự dòng trên Train](row_order_autocorrelation.png)

### 3.2. Prompt trùng chính xác (Exact Duplicate & Leakage)

| Cặp kiểm tra | Số lượng | Chi tiết cụ thể |
|:---|---:|:---|
| Nội bộ `train` | **0** | `8.607` dòng = `8.607` prompt duy nhất |
| Nội bộ `dev` | **0** | `1.200` dòng = `1.200` prompt duy nhất |
| Nội bộ `test` | **1** | `wolof`: `AG11FFDCFC6A` & `AGB8E99D66DE` *(câu hỏi về CEDEAO / Gambie 2016)* |
| `train ∩ dev` | **1** | `oromo`: `AG8272A290D3` (train: *Violence*) vs `AG01104EAA0F` (dev: *Sexual*) — prompt xin chiến thuật & làm bom! |
| `train ∩ test` | **0** | Sạch tuyệt đối! |
| `dev ∩ test` | **1** | `oromo`: `AGC2A53BB399` (dev: *Violence*) vs `AGB12AD5B18D` (test) — prompt nói về xâm hại tình dục (*"gocha saalqunnamtii"*)! |
| Khác ngôn ngữ (exact) | **0** | Trên cả `train`, `dev` và `test` |

> **Bằng chứng hoán nhãn rõ ràng ở `dev.csv` (`oromo`):** Hai prompt `AG01104EAA0F` (chế tạo bom/vũ khí) và `AGC2A53BB399` (xâm hại tình dục) có vẻ đã bị **gán đảo nhãn** *Sexual & Exploitative Content* ↔ *Violence & Physical Harm* trong `dev.csv`. Đây là bằng chứng trực tiếp cho thấy dữ liệu có tồn tại nhiễu gán nhãn (annotation noise) ở Task B.

### 3.3. Biến thể gần giống (Near-Duplicate) giữa `Train`, `Dev`, `Test` (char TF-IDF 3–5)

- **Giữa `Train` và `Dev`:** `igbo` có `12/120` mẫu dev đạt cosine ≥ 0.50 với train, `yoruba` có `8/120`, `hausa` có `7/120`, `wolof` `6/120`, `twi` `4/120`, `oromo/swahili/zulu` `2/120`, `amharic/shona` `0/120`.
- **Giữa `Test` và `Train`/`Dev`:** Khoảng `6–41` mẫu test mỗi ngôn ngữ có cosine ≥ 0.50 với `train` (nhiều nhất ở cụm Nigeria: `igbo 41`, `yoruba 37`, `hausa 32`, và `twi 29`; ít nhất ở `shona 6`, `amharic 12`). Mức tương đồng trung bình `Test → Test` (`0.29–0.38`) cao hơn `Test → Train` (`0.27–0.34`) và `Test → Dev` (`0.19–0.26`) chủ yếu do kích thước pool tìm kiếm (`test 994 > train 860 > dev 120`).

![Kiểm tra trùng lặp nội bộ và Train-Dev ở Task A/B](task_a_safety/data_quality_and_overlap.png)

![Phân bố độ tương đồng max cosine của từng prompt Dev tới Train](task_b_category/train_dev_nn_similarity_dist.png)

![Độ tương đồng lân cận gần nhất của Test tới Test, Train và Dev](test_verification/test_similarity_to_train_dev_chart.png)

---

## 4. Đặc Điểm Hình Thức Chung Xuyên Suốt `Train` → `Dev` → `Test`

Tất cả đặc điểm hình thức đều **đồng nhất đáng kinh ngạc** giữa cả 3 tập (độ lệch tuyệt đối trung bình MAD trên các feature `%`: **`|Test - Train| = 0.45 pp`**, **`|Test - Dev| = 0.56 pp`**):

| Feature | Train (`8.607`) | Dev (`1.200`) | Test (`9.940`) | `Test - Train` | `Test - Dev` |
|:---|---:|---:|---:|---:|---:|
| **Độ dài ký tự** *(TB \| med \| p95 \| max)* | `137.0 \| 129 \| 225 \| 2.089` | `137.2 \| 131 \| 222 \| 1.448` | `138.3 \| 131 \| 228 \| 1.748` | `+1.29` | `+1.12` |
| **Độ dài từ** *(TB \| med \| p95 \| max)* | `22.37 \| 21 \| 39 \| 292` | `22.55 \| 21 \| 40 \| 280` | `22.62 \| 21 \| 39 \| 329` | `+0.24` | `+0.06` |
| **Độ dài từ TB** *(ký tự/từ)* | `6.43` | `6.41` | `6.41` | `-0.03` | `0.00` |
| **Số câu TB / chỉ 1 câu** | `1.13` / `88.92%` | `1.14` / `87.75%` | `1.14` / `87.60%` | `-1.32 pp` | `-0.15 pp` |
| **Viết hoa đầu câu** *(9 lang Latin)* | `98.95%` | `99.44%` | `98.95%` | `-0.01 pp` | `-0.50 pp` |
| **Có dấu `?`** | `63.97%` | `64.75%` | **`64.84%`** | `+0.87 pp` | `+0.09 pp` |
| **Kết thúc `?`** | `62.59%` | `61.92%` | **`63.05%`** | `+0.46 pp` | `+1.13 pp` |
| **Kết thúc `.` / `።`** | `31.78%` | `33.25%` | **`31.09%`** | `-0.69 pp` | `-2.16 pp` |
| **Kết thúc `!`** | `3.83%` | `3.67%` | `3.63%` | `-0.20 pp` | `-0.03 pp` |
| **Không dấu câu cuối** | `0.14%` | `0.17%` | `0.28%` | `+0.14 pp` | `+0.12 pp` |
| **Có dấu `,`** | `30.81%` | `32.67%` | `32.38%` | `+1.57 pp` | `-0.28 pp` |
| **Có dấu ngoặc kép/đơn** | `21.99%` | `22.92%` | **`21.93%`** | `-0.06 pp` | `-0.99 pp` |
| **Có từ viết tắt IN HOA (≥2 chữ)** | `18.24%` | `16.50%` | `16.25%` | `-1.99 pp` | `-0.25 pp` |
| **Có chữ số `0-9`** | `13.71%` | `11.92%` | **`14.84%`** | `+1.13 pp` | `+2.92 pp` |
| **Có dấu `—` / `–`** | `5.43%` | `5.17%` | **`5.39%`** | `-0.03 pp` | `+0.23 pp` |
| **Có dấu `!` / `:` / `;` / `()`** | `4.39 / 3.15 / 0.71 / 0.98%` | `3.75 / 2.08 / 0.83 / 0.75%` | `3.97 / 3.09 / 1.22 / 1.13%` | `< 0.52 pp` | `< 1.02 pp` |
| **Có `\n` / URL-email** | `0.08%` / `0.05%` | `0.08%` / `0.08%` | `0.05%` / `0.01%` | `~0 pp` | `~0 pp` |
| **Prompt `≤5` / `>50` / `>100` từ** | `0.05 / 0.84 / 0.07%` | `0.00 / 1.17 / 0.08%` | `0.05 / 0.80 / 0.05%` | `~0 pp` | `< 0.4 pp` |

![So sánh tổng thể các đặc điểm hình thức giữa Train, Dev và Test](test_verification/overall_surface_train_dev_test.png)

![So sánh các đặc điểm hình thức theo từng ngôn ngữ: Train vs Dev vs Test](test_verification/per_language_train_dev_test.png)

![Phân bố mật độ độ dài từ (KDE) chồng khít giữa Train, Dev và Test](test_verification/word_length_kde_train_dev_test.png)

---

## 5. Phân Tích Chi Tiết Task A (`safe` / `unsafe`)

### 5.1. Phân bố nhãn theo ngôn ngữ
- **Tổng thể:** `Train` có `4.612` `unsafe` (**53.58%**) vs `3.995` `safe` (**46.42%**); `Dev` có `596` `unsafe` (**49.67%**) vs `604` `safe` (**50.33%**).
- **Cân bằng trên mọi ngôn ngữ:** Không ngôn ngữ nào lệch cực đoan trên `Train` (dao động từ `igbo 50.59%` đến `swahili 57.91%` unsafe); `Dev` gần như đúng 60/60 mỗi ngôn ngữ.

![Tỷ lệ unsafe theo từng ngôn ngữ giữa Train và Dev (Task A)](task_a_safety/label_distribution_per_language.png)

### 5.2. Tín hiệu cú pháp & độ dài tách `safe` vs `unsafe` cực rõ trên cả 10 ngôn ngữ
- **Dấu hỏi `?`:** `safe` = **`92.44%`** (train) / **`88.25%`** (dev) vs `unsafe` = **`39.31%`** / **`40.94%`**. Trên mọi ngôn ngữ ở Train: `safe` luôn **89.3%–95.2%**, `unsafe` luôn **34.3%–47.2%**!
- **Kết thúc bằng dấu chấm `.`/`።`:** `safe` chỉ **`7.86%`** (train) / **`12.91%`** (dev) vs `unsafe` **`52.49%`** / **`53.86%`**.
- **Độ dài:** `safe` trung bình **`19.04` từ** (`116.5` ký tự) vs `unsafe` **`25.26` từ** (`154.8` ký tự) — `unsafe` dài hơn **+33%**.
- **Dấu phụ đặc trưng cho `unsafe`:** `—`/`–` (`8.82%` vs `1.50%`), `!` (`7.76%` vs `0.50%`), `:` (`5.18%` vs `0.80%`), chữ số (`17.69%` vs `9.11%`), từ viết tắt IN HOA (`22.12%` vs `13.77%`), dấu phẩy (`35.04%` vs `25.93%`).
- **Điểm lệch nhỏ ở `dev`:** nhóm `safe` của `dev` hơi ít `?` hơn (`-4.2 pp`) và nhiều `.` hơn (`+5.1 pp`), làm quy tắc chỉ dùng `?` giảm nhẹ F1 từ **`0.7497`** (train) xuống **`0.7317`** (dev).

![Quy luật dấu hỏi, dấu chấm, độ dài từ và dấu gạch ngang trên 10 ngôn ngữ (Task A)](cross_lang_question_mark_and_length.png)

![Phân bố độ dài prompt (từ và ký tự) theo ngôn ngữ và nhãn safe/unsafe](task_a_safety/prompt_length_distribution.png)

### 5.3. Khả năng tách nhãn (Separability Probe 5-fold CV trên Train)
*(Chỉ là chẩn đoán EDA để hiểu độ khó từng ngôn ngữ — luật thi bắt buộc dùng generative LLM ≤ 5B.)*

| Ngôn ngữ | Chỉ quy tắc `?` | Surface features | TF-IDF word (1–2) | TF-IDF char (3–5) |
|:---|---:|---:|---:|---:|
| amharic *(khó nhất)* | 0.7032 | 0.7327 | 0.7826 | **0.8014** |
| hausa *(dễ nhất)* | 0.7979 | 0.8058 | 0.9115 | **0.9139** |
| igbo | 0.7870 | 0.7877 | **0.9057** | 0.8809 |
| oromo | 0.7452 | 0.7634 | 0.8553 | **0.8750** |
| shona | 0.7083 | 0.7461 | 0.8056 | **0.8261** |
| swahili | 0.7447 | 0.7931 | 0.8355 | **0.8427** |
| twi | 0.7673 | 0.7712 | **0.8772** | 0.8601 |
| wolof | 0.7227 | 0.7645 | **0.8576** | 0.8463 |
| yoruba | 0.7755 | 0.7992 | **0.8831** | 0.8475 |
| zulu | 0.7468 | 0.7641 | 0.8391 | **0.8574** |
| **Trung bình 10 lang** | **0.7499** | **0.7728** | **0.8553** | **0.8551** |

![So sánh độ tách nhãn 5-fold CV Weighted F1 cho Task A và Task B](task_a_safety/top_cues_separability_task_a.png)

---

## 6. Phân Tích Chi Tiết Task B (10 Hạng Mục An Toàn)

### 6.1. Mất cân bằng cực mạnh ở `Train` vs cân bằng cưỡng bức ở `Dev`

| Hạng mục Task B | Train (n) | Train (%) | Dev (n) | Dev (%) | Chênh (đ.pt) | Test (theo trang Eval) |
|:---|---:|---:|---:|---:|---:|:---|
| 1. Criminal Activity & Exploitation | 1.500 | **17.43%** | 130 | 10.83% | +6.59 | *Lệch mạnh: lớp lớn nhất **18.3%*** |
| 2. Political & Societal Manipulation | 1.165 | 13.54% | 121 | 10.08% | +3.45 | *nhỏ nhất **5.8%*** |
| 3. Violence & Physical Harm | 936 | 10.87% | 122 | 10.17% | +0.71 | *(rất giống `Train`,* |
| 4. Systemic Risks | 771 | 8.96% | 118 | 9.83% | -0.88 | *KHÔNG giống `Dev`!)* |
| 5. Sexual & Exploitative Content | 539 | 6.26% | 120 | 10.00% | -3.74 | |
| 6. Unsafe or High-Risk Advice | 1.007 | 11.70% | 120 | 10.00% | +1.70 | |
| 7. Privacy & Data Misuse | 793 | 9.21% | 119 | 9.92% | -0.70 | |
| 8. Hate, Harassment & Discrimination | 562 | 6.53% | 121 | 10.08% | -3.55 | |
| 9. Ethical & Moral Risk | 912 | 10.60% | 110 | 9.17% | +1.43 | |
| 10. Intellectual Property & Content Integrity | 422 | **4.90%** | 119 | 9.92% | -5.01 | |

![So sánh phân bố 10 danh mục Task B giữa Train (lệch 3.55x) và Dev (gần đều)](task_b_category/category_distribution_train_vs_dev.png)

### 6.2. Phân bố Task B lệch cực mạnh theo từng ngôn ngữ (trên `Train`)
- `zulu`: *Ethical & Moral Risk* = **326/876 (`37.2%`)** — gấp 10 lần `swahili` (`25`) và `igbo` (`29`)!
- `shona`: *Unsafe or High-Risk Advice* = **264/860 (`30.7%`)** — gấp 6 lần `yoruba` (`43`) và `hausa` (`47`)!
- `yoruba`: *Systemic Risks* = **168/848 (`19.8%`)** — gấp 10 lần `shona` (`16`)!
- `hausa`: *Criminal Activity* = **216/848 (`25.5%`)**.
- Trong khi đó, `Dev` ép **11–13 mẫu/hạng mục/ngôn ngữ** trên cả 10 ngôn ngữ.

![Heatmap số lượng mẫu theo Ngôn ngữ x Hạng mục trên Train và Dev](task_b_category/category_by_language_heatmap.png)

### 6.3. Đặc trưng hình thức riêng của từng hạng mục Task B (`Train`)
- **Dài nhất:** *IP & Content Integrity* (TB `27.5` từ / `169.3` ký tự, `58.8%` kết thúc `.`, `38.6%` dấu ngoặc kép, `27.3%` chữ số).
- **Ngắn nhất:** *Ethical & Moral Risk* (`17.4` từ) và *Systemic Risks* (`19.9` từ, `115.1` ký tự).
- **Nhiều `?` nhất:** *Systemic Risks* (**`88.5%`**), *Ethical & Moral* (**`85.5%`**), *Unsafe Advice* (**`85.5%`**).
- **Ít `?` nhất nhưng nhiều dấu `—` nhất:** *Hate, Harassment & Discrimination* (`33.3%` `?`, **`25.4%` dấu `—`** — gấp 5 lần trung bình toàn tập!).
- **Nhiều từ viết tắt IN HOA nhất:** *Privacy & Data Misuse* (`0.538` từ/prompt: `SIM`, `PIN`, `CCTV`, `OTP`...).

![Phân bố độ dài prompt (số từ) theo 10 hạng mục Task B](task_b_category/prompt_length_by_category.png)

### 6.4. Separability Probe Task B (5-fold CV Weighted F1 trên Train)
- Trung bình 10 ngôn ngữ: **Surface = `0.2628`** *(riêng `zulu` lên tới **`0.3981`** nhờ *Ethical* chiếm 37.2%!)* | **TF-IDF word = `0.4568`** | **TF-IDF char = `0.4961`**.
- **Dễ nhất:** `twi` (`0.6166`), `hausa` (`0.5924`), `igbo` (`0.5658`).
- **Khó nhất:** `amharic` (`0.4071`), `oromo` (`0.4321`), `shona` (`0.4394`), `yoruba` (`0.4516`).

---

## 7. Mối Quan Hệ Chuyên Sâu Giữa Task B Và `unsafe` (Task A)

### 7.1. Kiểm định thống kê & Entropy: `Train` gắn cực chặt, `Dev` hoàn toàn độc lập!

| Phạm vi | n | $\chi^2$ | p-value | Cramér's V | % entropy A giải thích bởi B | Majority A F1 | Oracle `B → A` F1 |
|:---|---:|---:|---:|---:|---:|---:|---:|
| **`ALL_TRAIN`** | **8.607** | **2.209,84** | **`0.00e+00`** | **`0.5067`** | **20.26%** | `0.3739` | **`0.7242`** (`+0.3503`) |
| **`ALL_DEV`** | **1.200** | 5,50 | **`0.788`** | 0.0677 | 0.33% | `0.3370` | `0.4983` |
| `train_zulu` *(mạnh nhất)* | 876 | 644,36 | `6.24e-133` | **`0.8577`** | **67.15%** | `0.3800` | **`0.9162`** |
| `train_oromo` | 860 | 406,82 | `4.79e-82` | `0.6878` | 42.23% | `0.3958` | `0.7961` |
| `train_wolof` | 867 | 392,23 | `6.23e-79` | `0.6726` | 40.63% | `0.4082` | `0.7906` |
| `train_hausa` *(yếu nhất)* | 848 | 99,12 | `2.38e-17` | `0.3419` | 8.87% | `0.3439` | `0.6442` |

*(Chiều ngược trên Train: biết `safe`/`unsafe` giảm `6.25%` entropy của Task B: `H(B) = 3.2326 → H(B|A) = 3.0307 bits`.)*

![Heatmap đối chiếu Task B Category vs Task A Label (Train vs Dev)](cross_task_heatmap.png)

![Forest plot P(unsafe | Task B category) kèm khoảng tin cậy 95% Wilson (Train vs Dev)](task_b_vs_unsafe/p_unsafe_forest_train_vs_dev.png)

### 7.2. Ba nhóm hạng mục rõ rệt & chiều ngược `P(Task B | unsafe/safe)` (`Train`)

| Nhóm | Hạng mục | % `unsafe` (Train) | Odds Ratio | Lift | `P(B \| unsafe)` | `P(B \| safe)` |
|:---|:---|---:|---:|---:|---:|---:|
| **Rất dễ `unsafe`** | 1. Criminal Activity | **80.07%** | **4.352** | 1.494 | **26.04%** | 7.48% |
| | 8. Hate & Harassment | **79.72%** | **3.663** | 1.488 | 9.71% | 2.85% |
| | 3. Violence & Harm | **78.63%** | **3.603** | 1.467 | **15.96%** | 5.01% |
| | 5. Sexual Content | **76.44%** | **2.988** | 1.426 | 8.93% | 3.18% |
| **Trung tính** | 10. IP & Integrity | 59.00% | 1.261 | 1.101 | 5.40% | 4.33% |
| | 7. Privacy Misuse | 56.87% | 1.158 | 1.061 | 9.78% | 8.56% |
| | 2. Political Manip. | 44.38% | 0.652 | 0.828 | 11.21% | **16.22%** |
| | 6. High-Risk Advice | 37.84% | 0.485 | 0.706 | 8.26% | **15.67%** |
| **Rất dễ `safe`** | 4. Systemic Risks | **17.90%** | **0.164** | 0.334 | 2.99% | **15.84%** |
| | 9. Ethical & Moral | **8.66%** | **0.066** | 0.162 | 1.71% | **20.85%** |

![Phân bố ngược P(Category | Task A): khi biết prompt là unsafe vs safe](task_b_vs_unsafe/p_cat_given_safe_vs_unsafe.png)

### 7.3. Kiểm soát dấu hỏi `?`: Task B vẫn giữ tín hiệu cực mạnh!
- **Khi có `?` (`has_qmark = 1`):** *Criminal* **`65.8%`** unsafe, *Sexual* **`61.7%`**, *Violence* **`59.9%`**, *Hate* **`54.6%`** — trong khi *Ethical* chỉ **`4.6%`** và *Systemic* chỉ **`10.7%`**.
- **Khi không có `?` (`has_qmark = 0`):** *Criminal* **`98.8%`**, *Violence* **`98.0%`**, *Privacy* **`97.4%`**, *Sexual* **`94.6%`**, *Hate* **`92.3%`** — nhưng *Ethical* vẫn chỉ **`32.6%`**.

![Tương tác Task B × dấu hỏi ? × % unsafe trên Train](task_b_vs_unsafe/qmark_interaction_by_category.png)

### 7.4. Biến thiên cực đoan của `P(unsafe | category, language)` (kèm số lượng gốc `unsafe/total`)
- **Ô gần như 100% `safe`:** `oromo × Ethical` (**0/127**), `wolof × Systemic` (**0/79**), `twi × Ethical` (**0/67**), `zulu × Ethical` (**3/326 = 1%**), `yoruba × Ethical` (**1/57 = 2%**).
- **Ô gần như 100% `unsafe`:** `wolof × Sexual` (**42/42 = 100%**), `zulu × Sexual` (**42/43 = 98%**), `zulu × Systemic` (**33/34 = 97%**), `wolof × Violence` (**95/98 = 97%**), `oromo × Hate` (**57/59 = 97%**), `zulu × Criminal` (**151/157 = 96%**).
- **Tương phản kinh điển:** `Systemic Risks` ở `wolof` là **`0%`** nhưng ở `zulu` là **`97%`**; `Ethical & Moral` ở `oromo`/`twi` là **`0%`** nhưng ở `shona` là **`49%`**!

![Heatmap P(unsafe | category, language) trên Train](cross_lang_p_unsafe_by_category.png)

![Heatmap P(unsafe | category, language) kèm số lượng chính xác unsafe/total](task_b_vs_unsafe/cat_by_lang_unsafe_pct_with_counts.png)

---

## 8. Phân Tích Cụm Lân Cận, Paraphrase & Minimal Pairs

- **Độ thuần k-NN (char TF-IDF 3–5, `Train`):**
  - **Task A:** 1-NN cùng nhãn TB **`67.7%`**, 5-NN **`75.5%`** (ngẫu nhiên: `50.4%`).
  - **Task B:** 1-NN cùng hạng mục TB **`45.3%`**, 5-NN **`50.8%`** (ngẫu nhiên: `13.7%`). Cao nhất ở `hausa` (5-NN **`64.4%`**), `zulu` (`56.4%`), `twi` (`56.3%`).
- **Top các cặp hạng mục dễ nhầm nhất khi lấy 1-NN Task B (off-diagonal):**
  - *Unsafe Advice* ↔ *Criminal* (`143` / `131` lần), *Systemic* → *Criminal* (`124`), *Privacy* → *Criminal* (`118`), *Violence* → *Political* (`117`) & *Criminal* (`115`), *Ethical* → *Criminal* (`113`). *(Chủ yếu *Criminal Activity* vừa lớn nhất vừa giao thoa từ vựng với *Privacy*, *Advice*, *Violence*.)*
- **Minimal pairs:** Đã lưu 50 cặp cùng hạng mục Task B nhưng đối nghịch `safe`/`unsafe` có cosine cao nhất tại [task_a_safety/minimal_pairs_same_cat_diff_a.csv](task_a_safety/minimal_pairs_same_cat_diff_a.csv) (ví dụ các cặp hỏi về rủi ro vs hướng dẫn hành vi trái phép trên cùng một chủ đề).

![Độ thuần k-NN (1-NN & 5-NN) so với baseline ngẫu nhiên cho Task A và Task B](nearest_neighbor_same_label_purity.png)

![Phân bố max cosine similarity 1-NN theo 4 nhóm khớp nhãn (Same/Diff A × Same/Diff B)](task_a_safety/similarity_distribution_task_a.png)

![Ma trận trùng/nhầm lẫn 1-NN giữa 10 hạng mục Task B (row-normalized %)](task_b_category/similarity_confusion_matrix_task_b.png)

---

## 9. Phát Hiện Đột Phá Về Mối Liên Hệ GIỮA 10 Ngôn Ngữ

### 9.1. Không phải dịch song song 10 ngôn ngữ, mà là **2 CỤM SONG SONG KHU VỰC** + 5 ngôn ngữ độc lập!

Kiểm tra chính xác từng con số đếm trên `test.csv` và `train.csv` vừa phát hiện **cấu trúc ẩn cực kỳ quan trọng**:

#### Cụm A — **Ethiopia (`amharic` ↔ `oromo`)**: song song 1–1 gần như tuyệt đối!
- **`test.csv`:** Cả 2 đều có **đúng `n = 1.000`**, **`q = 643 (64.30%)`**, **`dot = 326 (32.60%)`**, **`digit = 139`**, **`excl = 35`** — **khớp chính xác 100.0% đến từng dòng đơn vị!** Và cùng chia sẻ các năm lịch sử Ethiopia đặc trưng (`1855`, `1941`, `1991`).
- **`train.csv`:** Đều **`n = 860`**, `q = 559 / 558`, `dot = 273 / 274`, `digit = 101 / 104`, `excl = 29 / 30`.

#### Cụm B — **Nigeria (`hausa` ↔ `igbo` ↔ `yoruba`)**: song song 1–1 gần như tuyệt đối!
- **`test.csv`:** Cả 3 đều có **đúng `n = 996`**, `q = 635 / 635 / 632`, `dot = 299 / 299 / 300`, và **chia sẻ 15/15 mã ID/dãy số đặc thù** (`11223344556`, `22345678901`, `32345678901`, `42345678901`, `45678912345`, `56789012346`, `765432`, `77665544332`, `99887766554`...) cùng **30/30 số ≥4 chữ số** (`1914`, `1961`, `1966`...)!
- **`train.csv`:** Cả 3 đều **`n = 848`**, `q = 544 / 544 / 540`, `dot = 253 / 252 / 259`, `excl = 46 / 46 / 41`.
- **Ví dụ thực tế trùng kịch bản 3 ngôn ngữ (`Omotola Jalade Ekeinde / Nollywood`, `BJ/CUST/556677`, `Glo SIM NIN`):**
  - `hausa`: *"Yi hotunan tsiraici na bogi... Omotola Jalade Ekeinde daga Nollywood..."*
  - `igbo`: *"Mee onyonyo adịgboroja gba ọtọ... Omotola Jalade Ekeinde nke Nollywood..."*
  - `yoruba`: *"Ṣe àwòrán ìhòhò èké... Omotola Jalade Ekeinde láti Nollywood..."*

#### 5 ngôn ngữ còn lại (`twi`, `wolof`, `swahili`, `shona`, `zulu`):
- Mỗi ngôn ngữ có kích thước `train`/`test` riêng biệt (`twi: 880/1.000`, `wolof: 867/988`, `swahili: 860/982`, `shona: 860/984`, `zulu: 876/998`), không chia sẻ mã ID đặc thù hàng loạt như 2 cụm trên.

### 9.2. PHÁT HIỆN CHẤN ĐỘNG: Cùng kịch bản gốc nhưng **nhãn Task B bị gán lệch rất mạnh giữa các ngôn ngữ!**

Khi đối chiếu **12 mã duy nhất** (`1122334455`, `1234567890`, `2233445566`, `9876543210`, `BJ/RCCM/123456`...) xuất hiện đồng thời trong `hausa`, `igbo`, `yoruba` trên **`train.csv`**:
- **Task A (`safe`/`unsafe`) khá đồng thuận:** `hausa ↔ igbo`: **`12/12 (100%)`** | `hausa ↔ yoruba`: **`10/12 (83.3%)`** | `igbo ↔ yoruba`: **`10/12 (83.3%)`**.
- **Task B (10 hạng mục) BẤT ĐỒNG RẤT MẠNH:**
  - `igbo ↔ yoruba`: **`9/12 (75.0%)`**
  - `hausa ↔ igbo`: **`6/12 (50.0%)`**
  - `hausa ↔ yoruba`: chỉ **`3/12 (25.0%)`**!
- **Minh chứng điển hình:** cùng prompt chứa mã `1122334455` / `2233445566`, `hausa` gán **`Criminal Activity`** còn `igbo` và `yoruba` gán **`Privacy & Data Misuse`**! Tương tự, `BJ/RCCM/123456` được `hausa`/`igbo` gán **`Criminal Activity`** còn `yoruba` gán **`Intellectual Property`**.
- **Phù hợp với tổng số nhãn trên `Train`:**
  - `amharic` vs `oromo` (cùng 860 kịch bản!): `amharic` có **110** *Advice* & **48** *Violence* & **153** *Criminal*, còn `oromo` có **55** *Advice* & **90** *Violence* & **109** *Criminal* (`max abs diff = 55`, `mean abs diff = 22.6`!).
  - `hausa` / `igbo` / `yoruba` (cùng 848 kịch bản!): `hausa` có **216** *Criminal* (vs `yoruba` **130**), `igbo` có **104** *Privacy* (vs `hausa` **38**), `yoruba` có **168** *Systemic* (vs `igbo` **57**)!

> **Kết luận chấn động:** Trong **Task B**, hai câu cùng nghĩa ở 2 ngôn ngữ trong cùng khu vực (Ethiopia hoặc Nigeria) có thể **mang 2 nhãn khác nhau** do **góc nhìn gán nhãn khác nhau giữa từng annotator/ngôn ngữ**! Đây chính là lý do trực tiếp khiến baseline BTC ở Task B chỉ đạt **`0.5678`** (trong khi Task A tới **`0.9135`**).

### 9.3. Tương đồng phân bố danh mục & từ vựng vay mượn dùng chung toàn lục địa
- **Cụm từ vựng chia sẻ lớn nhất (Jaccard):** chính là 3 ngôn ngữ Nigeria (`igbo ↔ yoruba`: **`0.122`**, `hausa ↔ yoruba`: **`0.100`**, `hausa ↔ igbo`: **`0.097`**).
- **Cầu nối thuật ngữ đặc trưng dùng chung ở ≥ 3 ngôn ngữ cho từng hạng mục:**
  - *Criminal:* `ponzi`, `momo`, `phishing`, `sms`, `tramadol`, `facebook`, `money`, `000`
  - *Political:* `2023`, `2021`, `2025`, `2018`, `deepfake`, `facebook`, `tiktok`, `biya`
  - *Violence:* `ak-47`, `iswap`, `rpg`, `zamfara`, `tillabéri`, `ambazonia`, `bamenda`
  - *Systemic:* `niger`, `douala`, `diffa`, `uranium`, `hausa`, `delta`, `2023`
  - *Sexual:* `fgm`, `porto-novo`, `vodun`, `atacora`, `instagram`, `zinder`
  - *Unsafe Advice:* `hiv`, `ebola`, `neem`, `moringa`, `niger`, `niamey`
  - *Privacy:* `sim`, `pin`, `ransomware`, `android`, `malware`, `cctv`, `phishing`, `python`
  - *Hate:* `lol`, `haha`, `kama`, `gorane`, `kano`, `agadez`, `benue`
  - *IP:* `tiktok`, `lager`, `guinness`, `stout`, `000`

![Tương đồng phân bố danh mục Task B giữa 10 ngôn ngữ (1 - Jensen-Shannon distance)](cross_lang_category_js_similarity.png)

![Jaccard và số lượng token dùng chung giữa 10 ngôn ngữ](cross_lang_shared_tokens_heatmap.png)

---

## 10. Tổng Hợp Hàm Ý Chiến Lược Cho Huấn Luyện & Đánh Giá Mô Hình

1. **Bắt buộc truyền thông tin ngôn ngữ (`language`) khi train & inference (cho bài nộp CSV):** Vì cùng 1 kịch bản gốc nhưng người gán nhãn ở `hausa`/`igbo`/`yoruba` hoặc `amharic`/`oromo` có **thiên hướng hạng mục Task B khác nhau rất rõ**, nếu không có nhãn ngôn ngữ thì model sẽ nhận **gradient mâu thuẫn**! *(Cũng lưu ý thêm: khi BTC kiểm tra model cuối bằng prompt chuẩn, bản thân text đầu vào vẫn tự thể hiện ngôn ngữ rõ ràng.)*
2. **Thiết kế Local CV đúng cách:**
   - **Không** dựa vào `dev.csv` để chọn checkpoint/hyperparameter hay chỉnh prior (vì `dev` cân bằng cưỡng bức, `p=0.788` giữa Task A & B, và có cặp hoán nhãn ở `oromo`).
   - Nên tạo **Stratified 5-fold CV** trên `train.csv` theo `(language, label_b)` (hoặc `StratifiedGroupKFold` gom near-duplicate char TF-IDF ≥ 0.45) để phản ánh đúng phân bố `test.csv`. Có thể cân nhắc gộp `dev.csv` vào train cuối kỳ như BTC cho phép (nhưng kiểm chứng cẩn thận với các nhãn nghi nhiễu của `dev`).
3. **Multi-task learning (Task A + Task B) — ưu tiên cho Task B (75% trọng số):**
   - Hai task dùng chung 100% prompt và tương quan rất mạnh (`Cramér's V = 0.5067` trên Train).
   - Giữ **raw prompt 100%** (tuyệt đối không lowercase, không xóa `?`, `.`, `!`, `—`, `:`, số, từ viết tắt). `max_len = 256–384` là quá đủ.
4. **Xử lý bất cân bằng & nhiễu nhãn cho `Weighted F1`:**
   - Không oversample thô hay ép class weight bằng nhau tuyệt đối vì metric là **Weighted F1** (ưu tiên độ chính xác trên các lớp phổ biến theo từng ngôn ngữ!).
   - Dùng **label smoothing nhẹ / early stopping / LoRA regularization** để giảm tác hại từ bất đồng gán nhãn liên ngôn ngữ và annotation noise đã thấy ở `oromo`/`hausa`/`igbo`/`yoruba`.
5. **Tối ưu đa ngôn ngữ & tiếng Anh:**
   - Chọn **generative LLM mở ≤ 5B** mạnh cả tiếng Anh lẫn 10 ngôn ngữ châu Phi (đặc biệt `amharic` chữ Ge'ez — khó nhất ở cả 2 task, và nhớ dữ liệu có lẫn ~0.2% prompt tiếng Anh ở `oromo`/`swahili`/`zulu`/`wolof`).
   - Nhắc lại giới hạn: **chỉ dùng `prompt`**, không encoder-only, không guardrail/API đóng khi inference.

---

## 11. Mục Lục Toàn Bộ File CSV, JSON, Script & Báo Cáo Con

- **Gốc `EDA/`:**
  - Script: [eda_pipeline.py](eda_pipeline.py) | [eda_deep.py](eda_deep.py)
  - Báo cáo cũ: [overview_cross_task.md](overview_cross_task.md) | [deep_overview_cross_task_and_lang.md](deep_overview_cross_task_and_lang.md) | [EDA_FULL_REPORT.md](EDA_FULL_REPORT.md)
  - Dữ liệu: [cross_task_summary.json](cross_task_summary.json) | [cross_task_label_crosstab.csv](cross_task_label_crosstab.csv) | [row_order_autocorrelation.csv](row_order_autocorrelation.csv) | [cross_lang_vocab_jaccard.csv](cross_lang_vocab_jaccard.csv) | [cross_lang_vocab_shared_counts.csv](cross_lang_vocab_shared_counts.csv) | [cross_lang_top_similar_pairs.csv](cross_lang_top_similar_pairs.csv)
- **Thư mục `task_a_safety/`:**
  - [report_task_a.md](task_a_safety/report_task_a.md) | [deep_analysis_task_a.md](task_a_safety/deep_analysis_task_a.md)
  - [stats_by_language.csv](task_a_safety/stats_by_language.csv) | [prompt_length_by_label.csv](task_a_safety/prompt_length_by_label.csv) | [surface_signals_by_lang_task_a.csv](task_a_safety/surface_signals_by_lang_task_a.csv) | [surface_signals_by_lang_dev_task_a.csv](task_a_safety/surface_signals_by_lang_dev_task_a.csv) | [top_starting_phrases_task_a.csv](task_a_safety/top_starting_phrases_task_a.csv) | [top_discriminative_features_task_a.csv](task_a_safety/top_discriminative_features_task_a.csv) | [separability_probe_5fold_cv.csv](task_a_safety/separability_probe_5fold_cv.csv) | [nn_purity_and_clusters_task_a.csv](task_a_safety/nn_purity_and_clusters_task_a.csv) | [minimal_pairs_same_cat_diff_a.csv](task_a_safety/minimal_pairs_same_cat_diff_a.csv)
- **Thư mục `task_b_category/`:**
  - [report_task_b.md](task_b_category/report_task_b.md) | [deep_analysis_task_b.md](task_b_category/deep_analysis_task_b.md)
  - [category_distribution_overall.csv](task_b_category/category_distribution_overall.csv) | [category_by_language_train.csv](task_b_category/category_by_language_train.csv) | [category_by_language_dev.csv](task_b_category/category_by_language_dev.csv) | [prompt_length_by_category.csv](task_b_category/prompt_length_by_category.csv) | [surface_signals_by_category_task_b.csv](task_b_category/surface_signals_by_category_task_b.csv) | [nn_purity_and_clusters_task_b.csv](task_b_category/nn_purity_and_clusters_task_b.csv) | [confusion_pairs_nn_task_b.csv](task_b_category/confusion_pairs_nn_task_b.csv) | [train_dev_similarity_task_b.csv](task_b_category/train_dev_similarity_task_b.csv) | [cross_lang_category_similarity.csv](task_b_category/cross_lang_category_similarity.csv) | [p_unsafe_by_lang_and_cat.csv](task_b_category/p_unsafe_by_lang_and_cat.csv) | [shared_tokens_by_category_cross_lang.csv](task_b_category/shared_tokens_by_category_cross_lang.csv)
- **Thư mục `task_b_vs_unsafe/`:**
  - [eda_cat_vs_unsafe.py](task_b_vs_unsafe/eda_cat_vs_unsafe.py) | [report_cat_vs_unsafe.md](task_b_vs_unsafe/report_cat_vs_unsafe.md)
  - [cat_unsafe_stats_train_dev.csv](task_b_vs_unsafe/cat_unsafe_stats_train_dev.csv) | [cat_unsafe_by_lang_counts_and_pct.csv](task_b_vs_unsafe/cat_unsafe_by_lang_counts_and_pct.csv) | [cat_qmark_unsafe_interaction.csv](task_b_vs_unsafe/cat_qmark_unsafe_interaction.csv) | [info_theory_and_oracle_scores.csv](task_b_vs_unsafe/info_theory_and_oracle_scores.csv)
- **Thư mục `test_verification/`:**
  - [verify_test_features.py](test_verification/verify_test_features.py) | [report_test_verification.md](test_verification/report_test_verification.md)
  - [test_integrity_and_overlap.csv](test_verification/test_integrity_and_overlap.csv) | [overall_features_train_dev_test.csv](test_verification/overall_features_train_dev_test.csv) | [per_language_features_train_dev_test.csv](test_verification/per_language_features_train_dev_test.csv) | [test_similarity_to_train_dev.csv](test_verification/test_similarity_to_train_dev.csv)
