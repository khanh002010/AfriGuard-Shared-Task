# Thư Mục `add feature` — Đầy Đủ 16 Tổ Hợp Feature (AfriGuard)

Toàn bộ dữ liệu từ `public_data_dev/` và `test/` được **clone độc lập** vào từng thư mục con (giữ nguyên cấu trúc `task_a_safety/`, `task_b_category/`, `multilingual/`, `sample_submission.csv` không bị chỉnh sửa, **không có cột `response`** và **100% không dùng nhãn để tính feature — an toàn không rò rỉ**).

## 1. Định nghĩa 4 nhóm feature (20 cột tổng cộng)

| Nhóm | Số cột | Các cột được thêm | Ý nghĩa (từ kết quả EDA) |
|:---|---:|:---|:---|
| `lang` | 3 | `language_name`, `script_type`, `region_cluster` | Phân biệt hệ chữ (`geez`/`latin`) và 2 cụm song song khu vực (`ethiopia`: am/om, `nigeria`: ha/ig/yo, `other`). |
| `length` | 4 | `prompt_words`, `prompt_chars`, `sentence_count`, `avg_word_len` | `unsafe` dài hơn ~33% so với `safe`; *IP* dài nhất, *Ethical* ngắn nhất. |
| `punct` | 7 | `has_qmark`, `ends_qmark`, `ends_period`, `has_emdash`, `has_colon`, `has_exclam`, `has_comma` | Quy luật mạnh nhất toàn tập (`safe` có `?` 89–95% vs `unsafe` 34–47%; *Hate* có 25.4% dấu `—`). |
| `tokens` | 6 | `has_digit`, `digit_count`, `has_acronym`, `acronym_count`, `has_quote`, `non_ascii_ratio` | `unsafe` gấp đôi chữ số & viết tắt; *IP* giàu dấu ngoặc kép/chữ số; *Privacy* giàu acronym. |

## 2. Danh sách đầy đủ 16 thư mục tổ hợp ($2^4 = 16$)

| Thư mục | Số nhóm | Số cột thêm | Danh sách cột feature |
|:---|---:|---:|:---|
| `00_base_data/` | 0 | +0 | (giữ nguyên dữ liệu gốc) |
| `lang/` | 1 | +3 | language_name, script_type, region_cluster |
| `length/` | 1 | +4 | prompt_words, prompt_chars, sentence_count, avg_word_len |
| `punct/` | 1 | +7 | has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma |
| `tokens/` | 1 | +6 | has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `lang+length/` | 2 | +7 | language_name, script_type, region_cluster, prompt_words, prompt_chars, sentence_count, avg_word_len |
| `lang+punct/` | 2 | +10 | language_name, script_type, region_cluster, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma |
| `lang+tokens/` | 2 | +9 | language_name, script_type, region_cluster, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `length+punct/` | 2 | +11 | prompt_words, prompt_chars, sentence_count, avg_word_len, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma |
| `length+tokens/` | 2 | +10 | prompt_words, prompt_chars, sentence_count, avg_word_len, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `punct+tokens/` | 2 | +13 | has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `lang+length+punct/` | 3 | +14 | language_name, script_type, region_cluster, prompt_words, prompt_chars, sentence_count, avg_word_len, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma |
| `lang+length+tokens/` | 3 | +13 | language_name, script_type, region_cluster, prompt_words, prompt_chars, sentence_count, avg_word_len, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `lang+punct+tokens/` | 3 | +16 | language_name, script_type, region_cluster, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `length+punct+tokens/` | 3 | +17 | prompt_words, prompt_chars, sentence_count, avg_word_len, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |
| `lang+length+punct+tokens/` | 4 | +20 | language_name, script_type, region_cluster, prompt_words, prompt_chars, sentence_count, avg_word_len, has_qmark, ends_qmark, ends_period, has_emdash, has_colon, has_exclam, has_comma, has_digit, digit_count, has_acronym, acronym_count, has_quote, non_ascii_ratio |

## 3. Lưu ý sử dụng

- Thứ tự cột cho `train.csv` và `dev.csv`: `id, language, prompt, <feature_cols...>, label`.
- Thứ tự cột cho `test.csv`: `id, language, prompt, <feature_cols...>`.
- `sample_submission.csv` được giữ nguyên đúng 2 cột `id,label`.
- Có thể trỏ trực tiếp bất kỳ thư mục tổ hợp nào làm `public_data_dev` / `test` khi chạy thí nghiệm A/B với các notebook trong `notebook/`.
