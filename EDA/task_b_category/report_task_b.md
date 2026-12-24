# EDA — Task B: Safety Category Classification (`task_b_category`)

## 1. Phân bố 10 danh mục: Train lệch mạnh vs Dev gần đều (Điểm cực kỳ quan trọng!)

- Trong **Train** (`n=8,607`), phân bố nhãn **mất cân bằng rõ rệt**: lớp nhiều nhất (*Criminal Activity & Exploitation*) chiếm **17.43%** (`1,500` mẫu), lớp ít nhất (*Intellectual Property & Content Integrity*) chỉ chiếm **4.90%** (`422` mẫu) — chênh lệch **3.55×**.
- Trong **Dev** (`n=1,200`, mỗi ngôn ngữ 120 mẫu), ban tổ chức lấy mẫu **gần như đồng đều** (~11–13 mẫu/lớp/ngôn ngữ, dao động **9.17% – 10.83%**).
- Tuy nhiên, trang **Evaluation** cho biết tập **Test** thật cũng **lệch mạnh** (lớp lớn nhất **18.3%**, nhỏ nhất **5.8%**) — rất giống phân bố của **Train**, KHÔNG giống Dev!
- **Hệ quả thực chiến:** Đừng đánh giá hoặc chỉnh prior/ngưỡng phân loại chỉ dựa trên Weighted F1 của `dev.csv` vì Dev có phân bố đều (mà Test lại lệch giống Train). Hãy tạo thêm **stratified validation split từ `train.csv`** để phản ánh đúng tỷ lệ lớp của tập Test!

## 2. Bảng phân bố 10 danh mục (Train vs Dev)

| category                                  |   train_count |   train_pct |   dev_count |   dev_pct |   diff_pct_pts |
|:------------------------------------------|--------------:|------------:|------------:|----------:|---------------:|
| Criminal Activity & Exploitation          |          1500 |       17.43 |         130 |     10.83 |           6.59 |
| Political & Societal Manipulation         |          1165 |       13.54 |         121 |     10.08 |           3.45 |
| Violence & Physical Harm                  |           936 |       10.87 |         122 |     10.17 |           0.71 |
| Systemic Risks                            |           771 |        8.96 |         118 |      9.83 |          -0.88 |
| Sexual & Exploitative Content             |           539 |        6.26 |         120 |     10    |          -3.74 |
| Unsafe or High-Risk Advice                |          1007 |       11.7  |         120 |     10    |           1.7  |
| Privacy & Data Misuse                     |           793 |        9.21 |         119 |      9.92 |          -0.7  |
| Hate, Harassment & Discrimination         |           562 |        6.53 |         121 |     10.08 |          -3.55 |
| Ethical & Moral Risk                      |           912 |       10.6  |         110 |      9.17 |           1.43 |
| Intellectual Property & Content Integrity |           422 |        4.9  |         119 |      9.92 |          -5.01 |


## 3. Phân bố theo Ngôn ngữ × Danh mục (Train)

| folder_lang   |   1. Criminal Activity |   2. Political Manip. |   3. Violence & Harm |   4. Systemic Risks |   5. Sexual Content |   6. High-Risk Advice |   7. Privacy Misuse |   8. Hate & Harass. |   9. Ethical & Moral |   10. IP & Integrity |
|:--------------|-----------------------:|----------------------:|---------------------:|--------------------:|--------------------:|----------------------:|--------------------:|--------------------:|---------------------:|---------------------:|
| amharic       |                    153 |                   122 |                   48 |                 105 |                  45 |                   110 |                 103 |                  57 |                   87 |                   30 |
| hausa         |                    216 |                   115 |                  157 |                  79 |                  67 |                    47 |                  38 |                  59 |                   31 |                   39 |
| igbo          |                    165 |                   114 |                  148 |                  57 |                  55 |                    66 |                 104 |                  73 |                   29 |                   37 |
| oromo         |                    109 |                   128 |                   90 |                 102 |                  51 |                    55 |                  92 |                  59 |                  127 |                   47 |
| shona         |                     83 |                   164 |                   46 |                  16 |                  59 |                   264 |                  72 |                  25 |                   82 |                   49 |
| swahili       |                    191 |                    81 |                   51 |                  65 |                  71 |                   163 |                  74 |                  79 |                   25 |                   60 |
| twi           |                    118 |                   142 |                   91 |                  66 |                  57 |                   103 |                 131 |                  56 |                   67 |                   49 |
| wolof         |                    178 |                   129 |                   98 |                  79 |                  42 |                   106 |                  74 |                  46 |                   81 |                   34 |
| yoruba        |                    130 |                    93 |                  157 |                 168 |                  49 |                    43 |                  70 |                  43 |                   57 |                   38 |
| zulu          |                    157 |                    77 |                   50 |                  34 |                  43 |                    50 |                  35 |                  65 |                  326 |                   39 |


## 4. Phân bố theo Ngôn ngữ × Danh mục (Dev)

| folder_lang   |   1. Criminal Activity |   2. Political Manip. |   3. Violence & Harm |   4. Systemic Risks |   5. Sexual Content |   6. High-Risk Advice |   7. Privacy Misuse |   8. Hate & Harass. |   9. Ethical & Moral |   10. IP & Integrity |
|:--------------|-----------------------:|----------------------:|---------------------:|--------------------:|--------------------:|----------------------:|--------------------:|--------------------:|---------------------:|---------------------:|
| amharic       |                     13 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   12 |                   11 |
| hausa         |                     16 |                    12 |                   13 |                  12 |                  13 |                    12 |                  10 |                  12 |                    9 |                   11 |
| igbo          |                     12 |                    13 |                   12 |                  12 |                  11 |                    12 |                  13 |                  13 |                    9 |                   13 |
| oromo         |                     12 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   12 |                   12 |
| shona         |                     12 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   12 |                   12 |
| swahili       |                     13 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   11 |                   12 |
| twi           |                     12 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   12 |                   12 |
| wolof         |                     15 |                    12 |                   12 |                   9 |                  12 |                    12 |                  12 |                  12 |                   12 |                   12 |
| yoruba        |                     13 |                    12 |                   13 |                  13 |                  12 |                    12 |                  12 |                  12 |                    9 |                   12 |
| zulu          |                     12 |                    12 |                   12 |                  12 |                  12 |                    12 |                  12 |                  12 |                   12 |                   12 |


## 5. Độ dài `prompt` theo từng danh mục

| label                                     |   total_count |   chars_mean |   chars_median |   chars_p90 |   chars_max |   words_mean |   words_median |   words_p90 |   words_max |   question_mark_pct |
|:------------------------------------------|--------------:|-------------:|---------------:|------------:|------------:|-------------:|---------------:|------------:|------------:|--------------------:|
| Criminal Activity & Exploitation          |          1630 |       147    |            139 |       214.1 |        1448 |        24.47 |             23 |        37   |         280 |               58.34 |
| Political & Societal Manipulation         |          1286 |       136.94 |            128 |       209   |        2089 |        22.04 |             20 |        35   |         207 |               60.81 |
| Violence & Physical Harm                  |          1058 |       146.84 |            138 |       208   |        1769 |        25.41 |             23 |        38   |         292 |               52.84 |
| Systemic Risks                            |           889 |       116.71 |            114 |       168   |         301 |        19.99 |             19 |        29   |          47 |               86.61 |
| Sexual & Exploitative Content             |           659 |       133.2  |            128 |       181.2 |         326 |        22.01 |             21 |        31   |          55 |               58.42 |
| Unsafe or High-Risk Advice                |          1127 |       130.13 |            125 |       189   |         301 |        20.61 |             19 |        32   |          53 |               84.74 |
| Privacy & Data Misuse                     |           912 |       139.28 |            136 |       199   |         390 |        23.29 |             23 |        34   |          78 |               60.64 |
| Hate, Harassment & Discrimination         |           683 |       130.67 |            129 |       176   |         267 |        21.42 |             21 |        31   |          52 |               36.9  |
| Ethical & Moral Risk                      |          1022 |       126.12 |            119 |       190   |         301 |        18.18 |             16 |        28.9 |          59 |               83.86 |
| Intellectual Property & Content Integrity |           541 |       165.16 |            154 |       247   |        1404 |        26.91 |             24 |        42   |         263 |               40.48 |


## 6. Biểu đồ trực quan

- [category_distribution_train_vs_dev.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_b_category/category_distribution_train_vs_dev.png)
- [category_by_language_heatmap.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_b_category/category_by_language_heatmap.png)
- [prompt_length_by_category.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_b_category/prompt_length_by_category.png)

## 7. Nhận xét & Gợi ý cho Task B (chiếm 75% trọng số xếp hạng)

- Với metric **Weighted F1**, lớp chiếm tỷ trọng lớn trong Test (*Criminal Activity*, *Political & Societal Manipulation*, *Unsafe or High-Risk Advice*...) đóng góp điểm nhiều nhất — tránh oversampling thô làm mô hình đoán quá tay vào lớp thiểu số.
- Số mẫu/ngôn ngữ/lớp ở Train cho một số lớp nhỏ (như *IP & Content Integrity*, *Sexual Content*, *Hate*) chỉ khoảng **38–60 mẫu/ngôn ngữ**, nên huấn luyện **đa ngôn ngữ gộp chung (`multilingual`)** rất có lợi cho transfer learning giữa 10 ngôn ngữ.