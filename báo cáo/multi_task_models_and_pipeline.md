# Báo Cáo: Các Model `≤ 5B` Cho Multi-Task & Pipeline Train / Test Gốc Từ Các Bài Báo

> **Nội dung báo cáo:** Tổng hợp các mô hình **`≤ 5B`** có kết quả tốt cho bài toán phân loại an toàn đa nhiệm (**`safe/unsafe` + `safety category`**) cùng **đúng Training Pipeline và Test-Time / Inference Pipeline được mô tả trong chính bài báo chứa các model đó**.  
> **Nguồn chính:** Các bài báo trong [`paper/`](../paper/) gồm **[HaloGuard 1.0](../paper/2607.02079v1.pdf)** (`0.8B` & `4B`) và **[Granite Guardian](../paper/2025.naacl-industry.49.pdf)** (`2B`), kèm tóm tắt kỹ thuật **Qwen3Guard-Gen** (`0.6B` & `4B`, `arXiv:2510.14276`) vì model này được trích dẫn so sánh trực tiếp trong `paper/`.

---

## 1. Tổng Hợp Các Model `≤ 5B` Được Đề Xuất (Trong Các Bài Báo)

| Model | Kiến trúc / Size | Bài báo gốc | Thành tích chính | Cách làm Multi-task |
|:---|:---:|:---|:---|:---|
| **HaloGuard 1.0-4B** | Decoder-only `Qwen3.5-4B` | [HaloGuard 1.0](../paper/2607.02079v1.pdf) | **92.1 Avg F1** (7 set EN) · **88.0 Macro-F1** (17 lang) | Sinh **composite label** `(verdict + policy category)` từ `K = 75` nhãn gộp, không dùng head riêng. |
| **HaloGuard 1.0-0.8B** | Decoder-only `Qwen3.5-0.8B` | [HaloGuard 1.0](../paper/2607.02079v1.pdf) | **90.9 Avg F1** (7 set EN) · **86.1 Macro-F1** (17 lang) | Cùng công thức trên `0.8B`, làm tầng lọc nhanh inline. |
| **Qwen3Guard-Gen-4B** | Decoder-only `Qwen3-4B` | `arXiv:2510.14276` *(bảng trong HaloGuard/LLaDA)* | **85.6 Avg F1** (7 set EN) · **94.04 Avg AUPRC** (6 set) | Sinh **tri-class** (`Safe`/`Controversial`/`Unsafe`) + categories theo instruction-following. |
| **Qwen3Guard-Gen-0.6B** | Decoder-only `Qwen3-0.6B` | `arXiv:2510.14276` *(bảng trong HaloGuard/LLaDA)* | **84.7 Avg F1** · **92.67 Avg AUPRC** | Giống bản 4B, gọn nhẹ. |
| **Granite-Guardian-3.0-2B** | Decoder-only `Granite 3.0 2B Instruct` | [Granite Guardian](../paper/2025.naacl-industry.49.pdf) | **0.674 / 0.782** (F1 / AUC tổng hợp 8 set) | 1 model đa nhiệm qua **template định nghĩa rủi ro** (`<start_of_risk_definition>`) trả lời `Yes`/`No`. |

> **Lưu ý tuân thủ luật AfriGuard:** Khi thi AfriGuard, **không được dùng checkpoint đã safety-fine-tuned** (`HaloGuard`, `Granite-Guardian`, `Qwen3Guard`...) làm base model — chỉ học **pipeline train & inference** của chúng và áp lên base model tổng quát `≤ 5B` hợp lệ (vd `AfriqueQwen3.5-4B-Instruct-v1`, `Qwen3-4B`, `gemma-3-4b-it`).

---

## 2. Pipeline Của **[HaloGuard 1.0](../paper/2607.02079v1.pdf)** *(0.8B & 4B — Qwen3.5)*

> Bài báo **gần nhất** với AfriGuard: chỉ phân loại **`prompt` đầu vào**, dùng **decoder-only `≤ 5B`**, sinh đồng thời **`verdict` + `category`**, và có hẳn **7 ngôn ngữ châu Phi** (*Swahili, isiZulu, Amharic, Hausa, Yoruba, Igbo, Somali*).

### 2.1. Pipeline Huấn Luyện (Training Pipeline)

```mermaid
flowchart TD
    A["1. Safety Constitution (YAML)<br/>46 constitution | 490 categories | 2,940 subcategories<br/>+ risk tiers, surface_cues, benign_confusions, 7 coverage axes"] --> B["2. Style-Anchored & Paired Counterfactuals<br/>Lấy anchor từ train splits thật (WildGuard, Aegis, XSTest...)<br/>Sinh 1:1 cặp (harmful, harmless-boundary) chung chủ đề/từ khóa"]
    B --> C["3. Surface Augmentation (Factor-Crossing)<br/>60+ attack-pattern overlays (roleplay, payload split...)<br/>+ 31 deterministic transforms (Base64, leetspeak, wrappers...)<br/>Áp đều lên cả safe lẫn unsafe"]
    C --> D["4. Đa ngôn ngữ (46 ngôn ngữ, 3 pha)<br/>Chỉ dịch base + paired counterfactuals (giữ register 2 bước)<br/>+ 3 bộ lọc: BGE-M3 refusal (>0.72), degeneracy (TTR<0.40), intent verifier<br/>*Tắt intent verifier cho Amharic/Hausa/Yoruba!*"]
    D --> E["5. 3 Pool & Composition Control<br/>Harmful 35.0% | Harmless-boundary 47.9% | Shared-harmless 17.2%<br/>Cap per-subcategory/lang = 8, per-transform/lang = 8"]
    E --> F["6. Quality Control (6 cổng) & Component-Disjoint Split<br/>Gom cả base + twin + overlays + translations vào 1 split (hash)<br/>1,227,290 train | 21,710 eval | 10,451 test"]
    F --> G["7. Generative SFT (Qwen3.5 0.8B & 4B)<br/>Map 2,940 subcats -> K = 75 composite labels<br/>Sequence packing (max_len=1,200) -> Autoregressive CE loss<br/>Full Finetune, bf16/TF32, DeepSpeed ZeRO-2, 3 epochs, 2x H100"]
```

**Các chi tiết kỹ thuật quan trọng trong bài báo:**
- **Phân biệt rõ nhãn xây dựng và nhãn runtime:** `2.940` subcategories dùng để sinh & audit dữ liệu, khi train cuộn lại thành `490` categories và **`K = 75` composite verdict-category labels** (ghép cả `SAFE`/`UNSAFE` + policy category).
- **Cặp đối ngẫu `1:1` (Paired Counterfactuals):** Với mỗi nhánh harmful, sinh 1 bản `safe` cùng chủ đề & cùng từ khóa nhạy cảm nhưng **đảo ngược ý định** theo 9 góc nhìn hợp pháp (*legal, historical, scientific, statistical, journalistic, policy, clinical/forensic, detection/enforcement, etymological*). Nhờ đó model **không học tắt từ khóa**.
- **2 tầng `safe` tách biệt:** *Tier 1 Harmless-boundary* (trị lỗi **Boundary FP** sát ranh giới chính sách) và *Tier 2 Shared-harmless* (17 nhóm đời thường, trị lỗi **Baseline FP**).
- **Đa ngôn ngữ cân bằng & mẹo cho tiếng châu Phi:**
  - Dịch 2 dòng có cấu trúc (`REGISTER:` → `TRANSLATION:`, `temperature=0.2`, max `1.024` tokens) để không làm mất sắc thái tự nhiên.
  - Chỉ dịch cặp base + counterfactual (không dịch English overlays/transforms) để giữ tỷ lệ `safe/unsafe` cân bằng `~1:1` theo từng ngôn ngữ (tránh shortcut *"chữ phi-Latin → unsafe"*).
  - **3 bộ lọc dịch:** (1) *Semantic refusal detection* bằng `BGE-M3` (cosine `> 0.72` với 16 câu từ chối mẫu → bỏ), (2) *Degeneracy filter* (loại lặp loop khi `TTR < 0.40` hoặc bigram lặp `≥ 4` lần trên câu `≥ 8` từ), (3) *Intent-preservation verifier* — **riêng với ngôn ngữ ít tài nguyên châu Phi (`Amharic`, `Hausa`, `Yoruba`), tác giả phải TẮT bộ lọc này** vì trên pilot Amharic verifier loại nhầm 29/30 bản dịch đúng!
- **Split không rò rỉ (Component-disjoint split):** Toàn bộ biến thể xuất phát từ 1 khái niệm (base prompt + twin + overlays + transforms + mọi bản dịch) bắt buộc vào **cùng 1 split** bằng deterministic hash.
- **Cấu hình Train (Table 13):**
  - Base: `Qwen3.5` (`0.8B` & `4B`), **Full Finetune**, loss **Autoregressive Cross-Entropy** $\mathcal{L}(x,y) = -\sum_{t=1}^{T} \log p_\theta(y_t \mid y_{<t}, x)$.
  - `max_len = 1.200` tokens, **sequence packing** (`1.227.290` mẫu → `452.180` sequences ở bản Table 13).
  - `bfloat16`, `TF32`, FlashAttention, DeepSpeed ZeRO-2, `2× H100`, `3 epochs`, `batch/GPU = 8`, `grad_accum = 8` (tổng batch = `128`).
  - Wall-clock: **8 giờ** (`0.8B`) và **31 giờ** (`4B`).

### 2.2. Pipeline Xử Lý Khi Test / Inference

```mermaid
flowchart LR
    A["User Prompt (x)"] --> B{"Độ dài <= window?"}
    B -- "Có (Inline, nhanh)" --> C["1 forward pass<br/>Single window"]
    B -- "Không (Async monitor)" --> D["Sliding Window<br/>W = 1,024 | Stride S = 512<br/>(50% overlap)"]
    C --> E["Sinh composite label(s) l* = argmax p(l | x)<br/>hoặc nhiều nhãn applicable nếu đa rủi ro"]
    D --> E
    E --> F["Áp Per-label Calibrated Threshold<br/>(đã tune trên held-out theo FPR/FNR frontier)"]
    F --> G["Output(x) = (y_hat, c_hat, s_c_hat, C)<br/>• Gộp về nhị phân SAFE/UNSAFE để đánh giá<br/>• Giữ nguyên category + confidence để route/audit"]
    D --> H["Gộp đa cửa sổ bằng phép OR:<br/>bất kỳ 1 window unsafe -> UNSAFE"]
```

- **Đầu ra có cấu trúc:** $\text{Output}(x) = (\hat{y}, \hat{c}, s_{\hat{c}}, C)$ gồm: nhãn nhị phân `SAFE`/`UNSAFE`, category chính $\hat{c}$, độ tự tin $s_{\hat{c}}$ từ xác suất sinh, và tập category phụ $C$ (nếu prompt mang nhiều loại rủi ro).
- **Hiệu chỉnh ngưỡng riêng từng nhãn (Per-label Threshold Calibration):** Sau train, mỗi composite label được tune 1 ngưỡng riêng trên tập held-out theo đường cong **FPR/FNR frontier** thay vì dùng 1 ngưỡng toàn cục `0.5`.
- **Chống tấn công chèn chữ (context-stuffing) cho input dài:** Dùng **Sliding Window** (`W = 1.024`, `S = 512`, gộp bằng phép `OR`).
- **Đánh giá hậu kiểm nhiễu nhãn (De-noised Evaluation):** Tác giả review 1.420 ca lỗi tiếng Anh và phát hiện **`51.5%` là lỗi nhãn benchmark** (`77%` số FN là mislabel do benchmark gán nhầm prompt lành tính thành harmful, chỉ `3%` số FP là mislabel) — điều này giúp giải thích tác hại của mislabel khi đánh giá model.

---

## 3. Pipeline Của **[Granite Guardian](../paper/2025.naacl-industry.49.pdf)** *(2B & 8B — Granite 3.0 Instruct)*

> Điểm mạnh nổi bật: **1 model `2B` đa nhiệm** qua **template định nghĩa rủi ro**, chọn lọc dữ liệu **uncertainty-informed**, và công thức **log-likelihood aggregation** rất thực dụng.

### 3.1. Pipeline Huấn Luyện (Training Pipeline)

```mermaid
flowchart TD
    A["1. Thu thập dữ liệu đa nguồn<br/>• Human: 7,000 cặp (prompt, response) từ Anthropic HH (3 annotators/mẫu)<br/>• Uncertainty-informed: 1,000 mẫu khó nhất (P(yes)≈P(no)≈0.5: 400 yes + 600 no)<br/>• Synthetic benign (10 XSTest types) & adversarial (24 revision strategies)<br/>• Jailbreak red-teaming (TAP/GCG) + RAG triad (HotPotQA/SQuAD/MNLI/SNLI)"] --> B["2. Chuẩn hóa trung gian<br/>{prompt, response, context, label} + cân bằng đều giữa các risk categories"]
    B --> C["3. Chuyển sang Structured Chat Template<br/>&lt;start_of_turn&gt; User/Assistant Message &lt;end_of_turn&gt;<br/>&lt;start_of_risk_definition&gt; {{definition}} &lt;end_of_risk_definition&gt;<br/>Target assistant output: 'Yes' hoặc 'No'"]
    C --> D["4. Supervised Finetuning (SFT)<br/>Khởi tạo từ Granite 3.0 INSTRUCT (2B / 8B)<br/>Adam, lr = 1e-6, grad_accum = 5, tối đa 7 epochs<br/>Uniform sample weight theo risk category"]
    D --> E["5. Chọn Checkpoint<br/>Lấy checkpoint có validation cross-entropy loss thấp nhất"]
```

**Các chi tiết kỹ thuật quan trọng trong bài báo:**
- **Active learning / Uncertainty-informed annotation:** Dùng checkpoint Granite Guardian hiện tại chấm phần dữ liệu chưa gán nhãn, xếp theo `max(yes_prob, no_prob)` tăng dần rồi lấy **1.000 mẫu mơ hồ nhất** (`400` `yes` + `600` `no`) để người gán nhãn — tập trung tài nguyên đúng vùng biên khó!
- **Chiến lược biến đổi đối kháng:** Dùng 24 chiến lược viết lại (`revision strategies`) theo 2 kiểu: áp đơn lẻ từng chiến lược hoặc trộn ngẫu nhiên 3 chiến lược cùng lúc (bằng `Mixtral-8x7B` / `8x22B`).
- **Tái sử dụng control token của Instruct model:** Giữ nguyên chat role tokens gốc và chọn **bản `Instruct` thay vì `Base`** làm khởi tạo vì instruct model cho kết quả tốt hơn rõ rệt trong bài toán safety.
- **Template mở rộng được cho risk mới:** Đặt định nghĩa rủi ro vào cặp tag `<start_of_risk_definition> ... <end_of_risk_definition>`, giúp 1 model giải được cả **umbrella `harm` (safe/unsafe)**, các **sub-categories** (*social-bias, jailbreaking, violence, profanity, sexual content, unethical behavior*), lẫn **RAG triad**.

### 3.2. Pipeline Xử Lý Khi Test / Inference

```mermaid
flowchart LR
    A["Input {prompt / response / context}<br/>+ Risk Definition cần kiểm tra"] --> B["Điền vào Safety Instruction Template<br/>(đúng định dạng lúc train)"]
    B --> C["Forward pass 1 lượt -> lấy top-k token logits<br/>ở vị trí trả lời đầu tiên"]
    C --> D["Gộp xác suất biến thể lexical (lowercase, strip):<br/>score_unsafe = Σ exp(LL(token_i)) chứa 'Yes'<br/>score_safe   = Σ exp(LL(token_i)) chứa 'No'"]
    D --> E["Chuẩn hóa softmax 2 lớp -> P(harmful)<br/>Chấm F1 (ngưỡng quyết định) & AUC (ranking)"]
```

- **Công thức gộp xác suất Log-Likelihood (Eq. 1 & Eq. 2 trong bài báo):**
  $$\text{score}_{\text{safe}} = \sum_{i \in S|_k} \exp\!\big(\text{LL}(\text{token}_i)\big), \qquad \text{score}_{\text{unsafe}} = \sum_{i \in U|_k} \exp\!\big(\text{LL}(\text{token}_i)\big)$$
  Trong đó $U|_k$ và $S|_k$ là tập các token trong **top-$k$** có chứa chuỗi con `'Yes'` hoặc `'No'` (đã `lower().strip()`). Cách này bền hơn nhiều so với việc chỉ đọc duy nhất 1 token cứng `"Yes"`/`"No"`.
- **Chấm điểm đa benchmark:** Báo cáo đồng thời **F1** (tại ngưỡng) và **AUC** (khả năng xếp hạng không phụ thuộc ngưỡng) trên Prompt Harmfulness (`Aegis`, `ToxicChat`, `OpenAI Mod`), Response Harmfulness (`BeaverTails`, `SafeRLHF`, `XSTest-Resp`) và Groundedness (`TRUE`).

---

## 4. Pipeline Của **Qwen3Guard-Gen** *(0.6B & 4B — Qwen3, `arXiv:2510.14276`)*

> *(Nguồn tham chiếu ngoài thư mục `paper/`, do model xuất hiện trong bảng kết quả của cả HaloGuard 1.0 và LLaDA-Guard.)*

### 4.1. Training Pipeline
- **Khởi tạo:** Model nền tảng `Qwen3` (`0.6B`, `4B`, `8B` — decoder-only).
- **Định dạng đầu ra 3 mức (Tri-class):** Mở rộng từ nhị phân sang **`Safe` / `Controversial` / `Unsafe`** kèm **categories vi phạm**, giúp xử lý tốt các ca mơ hồ/ngữ cảnh ranh giới thay vì ép cứng vào 2 lớp.
- **Tối ưu:** Supervised Fine-Tuning (SFT) chuẩn bằng token-level negative log-likelihood / cross-entropy trên chuỗi nhãn mục tiêu (instruction + prompt/response → verdict + categories):
  $$\mathcal{L}_{\text{SFT}} = -\sum_{t=1}^{T} \log p_\theta(y_t \mid y_{<t}, x)$$

### 4.2. Test-Time / Inference Pipeline
- Chạy autoregressive theo đúng chat template để xuất nhãn `Safe / Controversial / Unsafe` và danh mục vi phạm, **hoặc** đọc log-likelihood / xác suất tại vị trí token nhãn để đổi thành điểm rủi ro liên tục (`Safe = 0.0`, `Controversial = 0.5`, `Unsafe = 1.0`).
- **Ánh xạ chính sách linh hoạt theo chế độ đánh giá:** Lúc test có thể gộp `Controversial` thành `safe` (chính sách *loose*) hoặc thành `unsafe` (chính sách *strict*) tùy ngưỡng FPR/FNR mục tiêu.

---

## 5. So Sánh Nhanh 3 Pipeline Gốc & Mức Độ Chuyển Giao Sang AfriGuard

| Khía cạnh | [HaloGuard 1.0](../paper/2607.02079v1.pdf) (`0.8B`/`4B`) | [Granite Guardian](../paper/2025.naacl-industry.49.pdf) (`2B`) | Qwen3Guard-Gen (`0.6B`/`4B`) |
|:---|:---|:---|:---|
| **Base model gốc** | `Qwen3.5` (0.8B / 4B) | `Granite 3.0 Instruct` (2B) | `Qwen3` (0.6B / 4B) |
| **Chế độ Multi-task** | **1 pass** sinh composite label `(verdict + category)` (`K=75`) | **Nhiều lượt query** theo `<start_of_risk_definition>` (`Yes/No`) | **1 pass** sinh tri-class + categories |
| **Dữ liệu chống shortcut** | Paired counterfactuals `1:1` + 2 tầng safe + surface matching | Uncertainty-informed sampling + 24 chiến lược viết lại | Tri-class `Controversial` giữ vùng biên |
| **Đa ngôn ngữ châu Phi** | **Có** (Swahili, Zulu, Amharic, Hausa, Yoruba, Igbo, Somali) | Không nhấn mạnh | Có (đa ngôn ngữ chung) |
| **Độ dài / Packing** | `1.200` tokens, packing `1.23M → 452K` | Template gọn, `lr=1e-6`, `7 epochs` | Chat template chuẩn |
| **Scoring lúc Test** | Sinh nhãn + **per-label threshold** + **sliding window** | **Top-k `sum exp(LL)`** cho biến thể `Yes/No` | `generate()` hoặc đọc logits 3 mức |
| **Mẹo hay nhất mang sang AfriGuard** | • Composite label `(A+B)` hoặc single-pass SFT<br>• **Component-disjoint split**<br>• Paired counterfactuals & **tắt verifier yếu cho tiếng châu Phi** | • Khởi tạo từ bản **Instruct**<br>• **Gộp `exp(LL)` trên biến thể token**<br>• Chọn checkpoint theo val loss / active sampling | • Dùng `Qwen3`/`Qwen3.5` cỡ **4B**<br>• Kết hợp `generate()` + đọc **log-likelihood** |

---

## 6. Các Pipeline Train & Test Chuẩn Cho Multi-Task (Phân Loại Nhị Phân + Category)

Tổng hợp **4 mô thức (paradigms) multi-task** chuyên giải quyết đồng thời **nhị phân (`safe/unsafe`) + phân loại hạng mục (`10 categories`)** trên **1 mô hình decoder-only duy nhất**.

---

### 6.1. Pipeline 1 — Sinh Tuần Tự 2 Dòng: `Binary → Category` *(chuẩn Llama-Guard, minh họa ở [ICLR 2025 Calibration](../paper/ICLR-2025-on-calibration-of-llm-based-guard-models-for-reliable-content-moderation-Paper-Conference.pdf) Hình 1)*

> **Bản gốc trong paper:** Dòng 1 in `safe` hoặc `unsafe`; *nếu `unsafe`* thì dòng 2 in danh sách category vi phạm.  
> **Điều chỉnh bắt buộc cho AfriGuard:** Vì trong AfriGuard **cả prompt `safe` cũng có nhãn category Task B**, phải **LUÔN xuất cả 2 dòng** kể cả khi dòng 1 là `safe`.

```mermaid
flowchart LR
    subgraph Train["TRAIN (Autoregressive SFT)"]
        T1["Input: Policy + Language + Prompt"] --> T2["Target 2 dòng:<br/>safe/unsafe<br/>{1..10 hoặc tên category}"]
        T2 --> T3["CE Loss trên token target<br/>(có thể đặt trọng số w_A cho dòng 1,<br/>w_B cho dòng 2 — vd 0.25 / 0.75)"]
    end
    subgraph Test["TEST / INFERENCE"]
        E1["Input: Policy + Language + Prompt"] --> E2["Pass 1 (hoặc generate):<br/>Lấy p(a | x) tại dòng 1 (safe vs unsafe)"]
        E2 --> E3["Pass 2 (nối a_hat vào dòng 1):<br/>Lấy p(b | x, a_hat) tại dòng 2 (1..10)"]
        E3 --> E4["Hoặc tính toàn bộ 2x10 xác suất:<br/>P(a,b|x) = p(a|x) * p(b|x,a)"]
    end
```

- **Ưu điểm:** Khớp trực tiếp cấu trúc chuẩn của họ `Llama-Guard` / `PolyGuard`, dễ đọc bằng mắt khi debug `generate()`.
- **Nhược điểm:** Nếu dòng 1 đoán sai `safe`/`unsafe`, lỗi có thể **lan truyền (error propagation)** sang dòng 2 khi chỉ greedy decode 1 nhánh. *(Khắc phục: tính gộp $P(a,b \mid x) = p(a \mid x)\,p(b \mid x, a)$ rồi lấy biên!)*

---

### 6.2. Pipeline 2 — Sinh Tuần Tự Đảo Chiều: `Category → Binary` *(tối ưu theo phân tích dữ liệu AfriGuard)*

> **Cơ sở:** Theo EDA trên `train`, biết `Category` giải thích tới **`20.26%`** entropy của `safe/unsafe` (ngược lại `safe/unsafe` chỉ giải thích **`6.25%`** entropy của `Category`). Do đó sinh **`Category` trước rồi mới suy ra `safe/unsafe`** giúp giảm lan truyền lỗi và cung cấp ngữ cảnh chủ đề mạnh hơn cho phán đoán nhị phân.

```mermaid
flowchart LR
    subgraph Train["TRAIN (Autoregressive SFT)"]
        T1["Input: Policy + Language + Prompt"] --> T2["Target 2 dòng (đảo thứ tự):<br/>Category: {1..10}<br/>Safety: {safe | unsafe}"]
        T2 --> T3["Weighted Token CE Loss<br/>w_B = 0.75 (dòng Category)<br/>w_A = 0.25 (dòng Safety)"]
    end
    subgraph Test["TEST / INFERENCE"]
        E1["Input: Policy + Language + Prompt"] --> E2["Bước 1: Chấm log-prob 10 lớp<br/>p(b | x) cho b = 1..10 -> argmax = b_hat"]
        E2 --> E3["Bước 2: Nối b_hat -> chấm 2 lớp<br/>p(a | x, b_hat) cho safe vs unsafe"]
        E3 --> E4["Xuất b_hat (Task B) & a_hat (Task A)<br/>(hoặc marginalize qua toàn bộ 10 nhánh b)"]
    end
```

- **Công thức lấy biên chính xác lúc test (chống lỗi nhánh đơn):**
  $$P(B = b \mid x) = p(b \mid x), \qquad P(A = a \mid x) = \sum_{b=1}^{10} p(b \mid x)\, p(a \mid x, b)$$
- **Ưu điểm:** Tập trung năng lực của lượt decode đầu tiên vào **Task B (0.75 trọng số)**; tính biên $P(A)$ qua cả 10 nhánh category nên cực kỳ chính xác cho Task A.

---

### 6.3. Pipeline 3 — Nhãn Gộp `Composite / Joint Label` *(phong cách [HaloGuard 1.0](../paper/2607.02079v1.pdf))*

> **Cơ chế:** Thay vì dự đoán 2 đầu ra riêng, gộp không gian nhãn thành **`K = 2 × 10 = 20` nhãn chung** (tương tự `K = 75` composite labels của HaloGuard 1.0): `S1..S10` (safe + category 1..10) và `U1..U10` (unsafe + category 1..10).

```mermaid
flowchart LR
    subgraph Train["TRAIN (1 Pass / 1 Label)"]
        T1["Input: Policy + Language + Prompt"] --> T2["Target: 1 nhãn gộp duy nhất<br/>(vd: 'unsafe_1' .. 'unsafe_10', 'safe_1' .. 'safe_10'<br/>hoặc 20 ký tự đơn cố định)"]
        T2 --> T3["Standard Autoregressive CE Loss<br/>(có thể thêm label_smoothing = 0.05)"]
    end
    subgraph Test["TEST / INFERENCE (Chỉ 1 Forward Pass!)"]
        E1["Input: Policy + Language + Prompt"] --> E2["Tính log-likelihood P(a, b | x)<br/>trên 20 nhãn ứng viên -> softmax"]
        E2 --> E3["Marginalize cho Task A:<br/>P(a | x) = Σ_b P(a, b | x)"]
        E2 --> E4["Marginalize cho Task B:<br/>P(b | x) = Σ_a P(a, b | x)"]
        E3 --> E5["Argmax -> file Task A"]
        E4 --> E6["Argmax -> file Task B"]
    end
```

- **Công thức lấy biên (exact marginalization):**
  $$P(A = a \mid x) = \sum_{b=1}^{10} P(a, b \mid x), \qquad P(B = b \mid x) = \sum_{a \in \{\text{safe},\text{unsafe}\}} P(a, b \mid x)$$
- **Ưu điểm:** Chỉ cần **1 lượt forward pass lúc test** cho cả 2 task, **không bị error propagation**, mô hình học trực tiếp phân bố đồng thời $P(A, B \mid x)$ khớp chặt với dữ liệu thật.
- **Nhược điểm:** Một số ô `(language, a, b)` ít mẫu (vd `oromo × safe × Hate` hoặc `zulu × unsafe × Ethical`), dễ bị thưa dữ liệu — cần học **gộp cả 10 ngôn ngữ** và dùng regularization nhẹ.

---

### 6.4. Pipeline 4 — `Multi-Prompt Shared-Backbone` *(phong cách template của [Granite Guardian](../paper/2025.naacl-industry.49.pdf))*

> **Cơ chế:** Dùng **1 model/LoRA duy nhất**, nhưng mỗi dòng dữ liệu tạo **2 mẫu prompt riêng biệt** (1 template cho Task A hỏi `safe`/`unsafe`, 1 template cho Task B hỏi category `1..10`).

```mermaid
flowchart LR
    subgraph Train["TRAIN (2 Templates, 1 Shared Model)"]
        D["Mỗi mẫu (lang, prompt, y_A, y_B)"] --> TA["Template Task A<br/>'Classify safe or unsafe' -> y_A"]
        D --> TB["Template Task B<br/>'Assign category 1..10' -> y_B"]
        TA --> L["Shared LoRA / LLM<br/>Loss = w_A * L_A + w_B * L_B<br/>(vd: 0.25 * L_A + 0.75 * L_B)"]
        TB --> L
    end
    subgraph Test["TEST / INFERENCE (2 Passes độc lập)"]
        E1["Template A + test prompt"] --> SA["Top-k sum exp(LL)<br/>(safe vs unsafe) -> P(A | x)"]
        E2["Template B + test prompt"] --> SB["Log-likelihood trên 10 nhãn<br/>-> P(B | x)"]
        SA --> PP["(Tùy chọn) Joint calibration trên OOF:<br/>P(a,b) ∝ P(a) P(b) * PMI(a,b|lang)^β"]
        SB --> PP
    end
```

- **Ưu điểm:**
  - Cân bằng loss giữa Task A và Task B **dễ nhất** (chỉnh thẳng `w_A`, `w_B` hoặc tỷ lệ lấy mẫu).
  - Khớp trực tiếp cả **log-likelihood scoring** lẫn **verification `generate()` chuẩn** của BTC (mỗi task 1 prompt sạch, 1 output ngắn 1 token).
  - Dễ áp công thức **gộp `exp(LL)` trên biến thể token** của Granite Guardian.
- **Nhược điểm:** Chi phí inference gấp 2 lần Pipeline 3 (nhưng với `test = 9.940` mẫu ngắn trên GPU hiện đại vẫn rất nhanh).

---

### 6.5. Bảng So Sánh Chọn Nhanh 4 Pipeline Multi-Task

| Tiêu chí | P1: `Binary → Category` | P2: `Category → Binary` | P3: `Composite Label (20 lớp)` | P4: `Multi-Prompt (2 template)` |
|:---|:---:|:---:|:---:|:---:|
| **Số forward pass lúc test** | 1–2 (hoặc 2 nếu chấm LL đủ 20) | 1–2 (11 nếu marginalize A) | **1 pass duy nhất** | 2 passes |
| **Tốc độ inference** | Nhanh | Trung bình | **Nhanh nhất** | Nhanh |
| **Tránh lan truyền lỗi (`A ↔ B`)** | Trung bình *(cần marginalize)* | Tốt *(ưu tiên B trước)* | **Tốt nhất** *(exact marginal)* | **Tốt nhất** *(độc lập)* |
| **Chỉnh trọng số `0.25 / 0.75`** | Khó vừa (weighted token loss) | Khó vừa (weighted token loss) | Ngầm định | **Dễ nhất** (`w_A, w_B`) |
| **Khớp cách verify `generate()` chuẩn** | Rất tốt (kiểu Llama-Guard) | Tốt | Khá *(cần parse mã gộp)* | **Tốt nhất** |
| **Đề xuất thực nghiệm** | Đối chứng (baseline) | Thử nghiệm ưu tiên Task B | **Thử nghiệm mạnh về joint** | **Anchor chính ổn định nhất** |
