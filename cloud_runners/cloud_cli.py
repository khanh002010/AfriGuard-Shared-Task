"""
CLI hợp nhất quản lý chạy GPU trên Modal.com & Kaggle, lưu toàn bộ kết quả về máy local.

Ví dụ:
  python cloud_runners/cloud_cli.py status
  python cloud_runners/cloud_cli.py modal-run --script cloud_runners/jobs/demo_gpu_check.py --gpu T4
  python cloud_runners/cloud_cli.py kaggle-push --job-dir cloud_runners/kaggle_jobs/demo_gpu_check --gpu NvidiaTeslaT4 --wait
  python cloud_runners/cloud_cli.py kaggle-pull --kernel khanh002010/demo-gpu-check
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import kaggle_runner as kr  # noqa: E402

CFG = json.loads((HERE / "gpu_config.json").read_text(encoding="utf-8"))


def cmd_status(_args):
    print("=" * 60)
    print("MODAL.COM STATUS")
    print("=" * 60)
    subprocess.run([sys.executable, "-m", "modal", "profile", "list"], check=False)
    print(f"GPU presets: {', '.join(CFG['modal']['gpu_presets'])}")

    print("\n" + "=" * 60)
    print("KAGGLE STATUS")
    print("=" * 60)
    subprocess.run([sys.executable, "-m", "kaggle", "kernels", "list", "--mine", "--page-size", "5"], check=False)
    print(f"Accelerator presets: {', '.join(CFG['kaggle']['accelerator_presets'])}")
    print(f"Local outputs dir  : {CFG['local_outputs_dir']}")


def cmd_modal_run(args):
    env = os.environ.copy()
    env["MODAL_GPU"] = args.gpu
    env["MODAL_CPU"] = str(args.cpu)
    env["MODAL_MEMORY_MB"] = str(args.memory_mb)
    env["MODAL_TIMEOUT_SEC"] = str(args.timeout)
    if args.pips:
        env["MODAL_EXTRA_PIPS"] = args.pips

    runner = HERE / "modal_runner.py"
    cmd = [
        sys.executable, "-m", "modal", "run", str(runner),
        "--script", str(Path(args.script).resolve()),
    ]
    if args.script_args:
        cmd += ["--args", args.script_args]
    if args.data_dir:
        cmd += ["--data-dir", str(Path(args.data_dir).resolve())]
    if args.out_dir:
        cmd += ["--out-dir", str(Path(args.out_dir).resolve())]
    if args.run_name:
        cmd += ["--run-name", args.run_name]

    print(f"[CLI] Chạy trên Modal | GPU={args.gpu} | CPU={args.cpu} | RAM={args.memory_mb}MB | Timeout={args.timeout}s")
    res = subprocess.run(cmd, env=env)
    sys.exit(res.returncode)


def cmd_kaggle_init(args):
    ds = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else []
    kr.init_job(args.name, code_file=args.code_file, accelerator=args.gpu, datasets=ds)


def cmd_kaggle_push(args):
    job_dir = Path(args.job_dir).resolve()
    ds = [d.strip() for d in args.datasets.split(",") if d.strip()] if args.datasets else None
    internet = None if args.internet is None else (args.internet.lower() == "true")
    pull_to = Path(args.out_dir).resolve() if args.out_dir else None
    kr.push_job(
        job_dir=job_dir,
        accelerator=args.gpu,
        timeout=args.timeout,
        internet=internet,
        datasets=ds,
        wait=args.wait,
        pull_to=pull_to,
        poll_sec=args.poll_sec,
    )


def cmd_kaggle_status(args):
    kr.get_status(args.kernel)


def cmd_kaggle_pull(args):
    out_dir = Path(args.out_dir).resolve() if args.out_dir else None
    kr.pull_output(args.kernel, out_dir=out_dir)


def cmd_kaggle_upload(args):
    kr.upload_dataset(
        data_dir=Path(args.data_dir).resolve(),
        slug=args.slug,
        title=args.title,
        update=args.update,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Unified Cloud GPU Runner (Modal.com & Kaggle) với kết quả lưu về máy.")
    sub = p.add_subparsers(dest="command", required=True)

    s_st = sub.add_parser("status", help="Kiểm tra kết nối cả Modal và Kaggle.")
    s_st.set_defaults(func=cmd_status)

    s_mr = sub.add_parser("modal-run", help="Chạy script Python trên GPU Modal.com và kéo output về máy.")
    s_mr.add_argument("--script", required=True, help="Đường dẫn file .py trên máy.")
    s_mr.add_argument("--script-args", default="", help="Tham số truyền vào script, đặt trong ngoặc kép.")
    s_mr.add_argument("--gpu", default=CFG["modal"]["default_gpu"], help="T4 | L4 | A10G | L40S | A100 | A100-80GB | H100 | A100:2 | L4,A10G | CPU")
    s_mr.add_argument("--cpu", type=float, default=CFG["modal"]["default_cpu"])
    s_mr.add_argument("--memory-mb", type=int, default=CFG["modal"]["default_memory_mb"])
    s_mr.add_argument("--timeout", type=int, default=CFG["modal"]["default_timeout_sec"])
    s_mr.add_argument("--data-dir", default="", help="Thư mục dữ liệu local nén gửi kèm lên Modal (vào $DATA_DIR).")
    s_mr.add_argument("--out-dir", default="", help="Thư mục lưu output local (mặc định: cloud_runners/outputs/modal).")
    s_mr.add_argument("--run-name", default="", help="Tên ngắn cho lần chạy.")
    s_mr.add_argument("--pips", default="", help="Các package pip cài thêm, cách nhau bằng dấu phẩy.")
    s_mr.set_defaults(func=cmd_modal_run)

    s_ki = sub.add_parser("kaggle-init", help="Tạo thư mục job Kaggle mới trên máy.")
    s_ki.add_argument("--name", required=True, help="Tên notebook/job Kaggle.")
    s_ki.add_argument("--code-file", default=None, help="File .ipynb hoặc .py sẵn có (bỏ trống sẽ tạo notebook demo).")
    s_ki.add_argument("--gpu", default=CFG["kaggle"]["default_accelerator"], help="NvidiaTeslaT4 | NvidiaTeslaP100 | NvidiaTeslaT4x2 | TpuVmV38 | None")
    s_ki.add_argument("--datasets", default="", help="Dataset sources, cách nhau dấu phẩy.")
    s_ki.set_defaults(func=cmd_kaggle_init)

    s_kp = sub.add_parser("kaggle-push", help="Push notebook/script lên Kaggle chạy GPU.")
    s_kp.add_argument("--job-dir", required=True, help="Thư mục chứa code + kernel-metadata.json.")
    s_kp.add_argument("--gpu", default=None, help="Ghi đè accelerator: NvidiaTeslaT4 | NvidiaTeslaP100 | NvidiaTeslaT4x2 | TpuVmV38 | None")
    s_kp.add_argument("--timeout", type=int, default=None, help="Timeout (giây).")
    s_kp.add_argument("--internet", default=None, choices=["true", "false"])
    s_kp.add_argument("--datasets", default="", help="Ghi đè danh sách datasets, cách nhau dấu phẩy.")
    s_kp.add_argument("--wait", action="store_true", help="Chờ Kaggle chạy xong rồi tự kéo output về máy.")
    s_kp.add_argument("--poll-sec", type=int, default=20)
    s_kp.add_argument("--out-dir", default="", help="Thư mục lưu output local khi dùng --wait.")
    s_kp.set_defaults(func=cmd_kaggle_push)

    s_ks = sub.add_parser("kaggle-status", help="Xem trạng thái kernel Kaggle.")
    s_ks.add_argument("--kernel", required=True, help="Ví dụ: khanh002010/demo-gpu-check")
    s_ks.set_defaults(func=cmd_kaggle_status)

    s_ko = sub.add_parser("kaggle-pull", help="Kéo toàn bộ output & log từ Kaggle về máy.")
    s_ko.add_argument("--kernel", required=True, help="Ví dụ: khanh002010/demo-gpu-check")
    s_ko.add_argument("--out-dir", default="", help="Thư mục lưu output trên máy.")
    s_ko.set_defaults(func=cmd_kaggle_pull)

    s_ku = sub.add_parser("kaggle-upload-data", help="Upload/cập nhật private dataset lên Kaggle.")
    s_ku.add_argument("--data-dir", required=True, help="Thư mục dữ liệu cần upload.")
    s_ku.add_argument("--slug", default=None, help="Ví dụ: khanh002010/afriguard-data")
    s_ku.add_argument("--title", default=None)
    s_ku.add_argument("--update", action="store_true", help="Cập nhật version mới nếu dataset đã tồn tại.")
    s_ku.set_defaults(func=cmd_kaggle_upload)

    return p


if __name__ == "__main__":
    parser = build_parser()
    parsed = parser.parse_args()
    parsed.func(parsed)
