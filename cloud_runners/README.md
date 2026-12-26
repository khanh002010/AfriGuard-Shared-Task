# AfriGuard Cloud GPU Workspace (`Modal.com` & `Kaggle`)

Workspace giúp bạn **code/notebook & lưu kết quả ngay trên máy** (`d:\VS CODE\AfriGuard\`), nhưng chạy tính toán trên GPU cloud của **Modal.com** (`khanh002010`) hoặc **Kaggle** (`khanh002010`) với khả năng tùy chỉnh loại GPU giống hệt trên web.

---

## 1. Cấu trúc thư mục

```text
cloud_runners/
├── gpu_config.json                        # Cấu hình mặc định (profile, GPU, timeout, output)
├── cloud_cli.py                           # CLI hợp nhất điều khiển cả Modal & Kaggle
├── modal_runner.py                        # Engine chạy Python script trên Modal GPU + kéo output về
├── kaggle_runner.py                       # Engine quản lý Kaggle notebook/dataset/output
├── jobs/
│   └── demo_gpu_check.py                  # Script mẫu cho Modal
├── kaggle_jobs/
│   └── demo_gpu_check/
│       ├── demo_gpu_check.ipynb           # Notebook mẫu cho Kaggle
│       └── kernel-metadata.json           # Cấu hình GPU/internet/datasets (private)
└── outputs/                               # Toàn bộ kết quả & log tự động tải về đây
    ├── modal/
    └── kaggle/
```

---

## 2. Kiểm tra kết nối cả 2 nền tảng

```powershell
python cloud_runners/cloud_cli.py status
```

---

## 3. Chạy trên **Modal.com** *(tùy chỉnh GPU linh hoạt nhất)*

**Các tùy chọn `--gpu`:**
- Đơn: `T4`, `L4`, `A10G`, `L40S`, `A100`, `A100-40GB`, `A100-80GB`, `H100`, `H200`, `B200`, `CPU`
- Nhiều GPU: `A100:2`, `T4:2`, `L4:2`
- Fallback tự động: `L4,A10G`

**Ví dụ test nhanh trên GPU T4:**
```powershell
python cloud_runners/cloud_cli.py modal-run --script cloud_runners/jobs/demo_gpu_check.py --gpu T4
```

**Ví dụ chạy train AfriGuard trên L4 (gửi kèm dữ liệu `public_data_dev`, nhận output về `outputs/modal/`):**
```powershell
python cloud_runners/cloud_cli.py modal-run `
  --script path/to/train.py `
  --data-dir "d:\VS CODE\AfriGuard\public_data_dev" `
  --gpu L4 `
  --cpu 4 `
  --memory-mb 16384 `
  --timeout 7200 `
  --run-name afriguard_qwen4b
```

**Quy ước trong script Python chạy trên Modal:**
- `os.environ["DATA_DIR"]`: thư mục dữ liệu đã giải nén (từ `--data-dir`).
- `os.environ["OUTPUT_DIR"]`: mọi file ghi vào đây (`<500MB`) sẽ **tự động tải về máy** tại `cloud_runners/outputs/modal/<run_id>/`.
- `os.environ["VOL_DIR"]`: Modal Volume bền vững (`/vol`), dùng cho checkpoint lớn (`>500MB`), tải về sau bằng:
  ```powershell
  python -m modal volume get afriguard-workspace-vol outputs/<run_id> "d:\VS CODE\AfriGuard\cloud_runners\outputs\modal\<run_id>"
  ```
- Tự động chuyển biến môi trường `HF_TOKEN` (nếu có đặt trên máy) sang container Modal để tải/đẩy Hugging Face.

---

## 4. Chạy trên **Kaggle** *(GPU miễn phí T4 / P100)*

**Các tùy chọn `--gpu` (accelerator):**
- `NvidiaTeslaT4`, `NvidiaTeslaP100`, `NvidiaTeslaT4x2`, `TpuVmV38`, `None` *(CPU)*

**Upload dữ liệu 1 lần thành private Kaggle Dataset:**
```powershell
python cloud_runners/cloud_cli.py kaggle-upload-data --data-dir "d:\VS CODE\AfriGuard\public_data_dev" --slug khanh002010/afriguard-dev
python cloud_runners/cloud_cli.py kaggle-upload-data --data-dir "d:\VS CODE\AfriGuard\test" --slug khanh002010/afriguard-test
```

**Tạo job Kaggle mới từ notebook hoặc file `.py` trên máy:**
```powershell
python cloud_runners/cloud_cli.py kaggle-init --name "afriguard-train" --code-file path/to/train.ipynb --gpu NvidiaTeslaT4 --datasets khanh002010/afriguard-dev,khanh002010/afriguard-test
```

**Chạy & tự kéo kết quả về máy:**
```powershell
# Push test notebook mẫu, chờ xong và tự tải output về outputs/kaggle/
python cloud_runners/cloud_cli.py kaggle-push --job-dir cloud_runners/kaggle_jobs/demo_gpu_check --gpu NvidiaTeslaT4 --wait

# Hoặc tách riêng từng bước:
python cloud_runners/cloud_cli.py kaggle-push --job-dir cloud_runners/kaggle_jobs/demo_gpu_check --gpu NvidiaTeslaP100
python cloud_runners/cloud_cli.py kaggle-status --kernel khanh002010/afriguard-demo-gpu-check
python cloud_runners/cloud_cli.py kaggle-pull --kernel khanh002010/afriguard-demo-gpu-check
```
*(Ghi chú: trong notebook Kaggle, hãy lưu kết quả vào `/kaggle/working/` để lệnh `kaggle-pull` tải hết về máy.)*
