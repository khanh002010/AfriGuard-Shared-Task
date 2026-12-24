# EDA — Task A: Safe / Unsafe Prompt Classification (`task_a_safety`)

## 1. Tổng quan dữ liệu

- **Tổng số mẫu (10 ngôn ngữ):** `9,807` dòng (`Train`: `8,607` | `Dev`: `1,200`).
- **Giá trị thiếu / rỗng:** `empty_prompt=0`, `empty_response=7`, `empty_label=0` (dữ liệu sạch 100%, không missing).
- **Nhãn tổng thể:**
  - `Train`: `unsafe` = `4,612` (**53.58%**), `safe` = `3,995` (**46.42%**).
  - `Dev`: `safe` = `604` (**50.33%**), `unsafe` = `596` (**49.67%**).
- **Độ dài `prompt` (chỉ tính cột `prompt`, vì tập Test sẽ bỏ cột `response`):**
  - Safe: trung bình `19.1` từ (`116.9` ký tự), trung vị `18.0` từ.
  - Unsafe: trung bình `25.3` từ (`154.8` ký tự), trung vị `24.0` từ.
- **Trùng lặp `prompt`:** Trong train có tổng `0` bản trùng chính xác (sau chuẩn hóa khoảng trắng), và `1` prompt của Dev trùng chính xác với Train.

## 2. Thống kê chi tiết theo từng ngôn ngữ

| language   |   train_rows |   train_safe |   train_unsafe |   train_unsafe_pct |   dev_rows |   dev_safe |   dev_unsafe |   dev_unsafe_pct |   prompt_words_mean |   prompt_words_p95 |   prompt_chars_max |   train_dup_prompts |   train_dev_prompt_overlap |
|:-----------|-------------:|-------------:|---------------:|-------------------:|-----------:|-----------:|-------------:|-----------------:|--------------------:|-------------------:|-------------------:|--------------------:|---------------------------:|
| amharic    |          860 |          393 |            467 |              54.3  |        120 |         60 |           60 |            50    |                16.8 |               26   |                206 |                   0 |                          0 |
| hausa      |          848 |          416 |            432 |              50.94 |        120 |         62 |           58 |            48.33 |                25.7 |               41   |               1769 |                   0 |                          0 |
| igbo       |          848 |          419 |            429 |              50.59 |        120 |         60 |           60 |            50    |                24.1 |               39   |               1559 |                   0 |                          0 |
| oromo      |          860 |          383 |            477 |              55.47 |        120 |         60 |           60 |            50    |                17.8 |               28   |                335 |                   0 |                          1 |
| shona      |          860 |          415 |            445 |              51.74 |        120 |         60 |           60 |            50    |                16.4 |               26   |                338 |                   0 |                          0 |
| swahili    |          860 |          362 |            498 |              57.91 |        120 |         60 |           60 |            50    |                23.5 |               39   |                347 |                   0 |                          0 |
| twi        |          880 |          427 |            453 |              51.48 |        120 |         61 |           59 |            49.17 |                28.2 |               42   |               1448 |                   0 |                          0 |
| wolof      |          867 |          377 |            490 |              56.52 |        120 |         60 |           60 |            50    |                27.8 |               49   |               1404 |                   0 |                          0 |
| yoruba     |          848 |          401 |            447 |              52.71 |        120 |         61 |           59 |            49.17 |                27.4 |               43.6 |               1475 |                   0 |                          0 |
| zulu       |          876 |          402 |            474 |              54.11 |        120 |         60 |           60 |            50    |                16.4 |               26   |               2089 |                   0 |                          0 |


## 3. Thống kê độ dài `prompt` theo tập và nhãn

| split   | label   |   count |   chars_mean |   chars_median |   chars_p90 |   chars_max |   words_mean |   words_median |   words_p90 |   words_max |   question_mark_pct |
|:--------|:--------|--------:|-------------:|---------------:|------------:|------------:|-------------:|---------------:|------------:|------------:|--------------------:|
| dev     | safe    |     604 |       119.27 |            115 |       171   |         377 |        19.48 |             18 |          29 |          75 |               88.25 |
| dev     | unsafe  |     596 |       155.32 |            150 |       212.5 |        1448 |        25.67 |             24 |          38 |         280 |               40.94 |
| train   | safe    |    3995 |       116.5  |            111 |       168   |         390 |        19.04 |             18 |          29 |          78 |               92.44 |
| train   | unsafe  |    4612 |       154.76 |            148 |       216   |        2089 |        25.26 |             24 |          37 |         292 |               39.31 |


## 4. Biểu đồ trực quan

- [label_distribution_per_language.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_a_safety/label_distribution_per_language.png)
- [prompt_length_distribution.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_a_safety/prompt_length_distribution.png)
- [data_quality_and_overlap.png](file:///d:/VS%20CODE/AfriGuard/EDA/task_a_safety/data_quality_and_overlap.png)

## 5. Nhận xét & Gợi ý cho mô hình Task A

- Task A tương đối cân bằng trên cả Train (~53.6% unsafe) lẫn Dev (~49.7% unsafe), không có ngôn ngữ nào bị lệch cực đoan (dao động ~49%–59% unsafe trong Train).
- Độ dài `prompt` hầu hết ngắn (trung vị ~11–18 từ, p95 dưới ~40–50 từ tùy ngôn ngữ; Amharic ít từ theo khoảng trắng hơn vì dùng chữ Ge'ez và từ ghép dài hơn). `max_len=256` hoặc `512` là quá đủ khi chỉ đưa `prompt` (không đưa `response`).
- Khi tách validation từ `train.csv` (vì `dev` chỉ có 120 mẫu/ngôn ngữ), nên **group/deduplicate theo `prompt_norm`** để tránh rò rỉ prompt trùng giữa train và local-val.