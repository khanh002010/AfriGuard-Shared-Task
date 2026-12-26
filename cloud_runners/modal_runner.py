"""
Modal.com GPU Runner cho AfriGuard Shared Task.

Cách chạy trực tiếp qua cloud_cli.py (khuyên dùng):
    python cloud_runners/cloud_cli.py modal-run --script cloud_runners/jobs/demo_gpu_check.py --gpu L4

Hoặc chạy thẳng qua Modal CLI:
    $env:MODAL_GPU="T4"; python -m modal run cloud_runners/modal_runner.py --script cloud_runners/jobs/demo_gpu_check.py
"""

import io
import json
import os
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
CONFIG_PATH = HERE / "gpu_config.json"
CFG = json.loads(CONFIG_PATH.read_text(encoding="utf-8")) if CONFIG_PATH.exists() else {}
M_CFG = CFG.get("modal", {})

APP_NAME = os.environ.get("MODAL_APP_NAME", M_CFG.get("app_name", "afriguard-gpu-runner"))
VOL_NAME = os.environ.get("MODAL_VOLUME_NAME", M_CFG.get("volume_name", "afriguard-workspace-vol"))
RAW_GPU = os.environ.get("MODAL_GPU", M_CFG.get("default_gpu", "L4")).strip()
if RAW_GPU.lower() in ("", "none", "cpu"):
    GPU_SPEC = None
elif "," in RAW_GPU:
    # Cho phép truyền danh sách fallback GPU, ví dụ "L4,A10G"
    GPU_SPEC = [g.strip() for g in RAW_GPU.split(",") if g.strip()]
else:
    GPU_SPEC = RAW_GPU

CPU_SPEC = float(os.environ.get("MODAL_CPU", M_CFG.get("default_cpu", 4)))
MEM_SPEC = int(os.environ.get("MODAL_MEMORY_MB", M_CFG.get("default_memory_mb", 16384)))
TIMEOUT_SEC = int(os.environ.get("MODAL_TIMEOUT_SEC", M_CFG.get("default_timeout_sec", 3600)))

EXTRA_PIPS = [
    p.strip()
    for p in os.environ.get("MODAL_EXTRA_PIPS", "").split(",")
    if p.strip()
]

BASE_PACKAGES = [
    "torch",
    "transformers>=4.57",
    "peft",
    "accelerate",
    "datasets",
    "scikit-learn",
    "pandas",
    "numpy",
    "safetensors",
    "bitsandbytes",
    "sentencepiece",
    "huggingface_hub",
    *EXTRA_PIPS,
]

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(*BASE_PACKAGES)
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _zip_local_dir(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in folder.rglob("*"):
            if fp.is_file():
                zf.write(fp, fp.relative_to(folder).as_posix())
    return buf.getvalue()


@app.function(
    image=image,
    gpu=GPU_SPEC,
    cpu=CPU_SPEC,
    memory=MEM_SPEC,
    timeout=TIMEOUT_SEC,
    volumes={"/vol": volume},
)
def run_job_remote(
    script_name: str,
    script_code: str,
    script_args: list[str],
    data_zip_bytes: bytes | None,
    run_id: str,
    env_vars: dict[str, str],
) -> dict:
    """Chạy script Python trên GPU Modal và đóng gói toàn bộ output trong /tmp/outputs gửi về máy."""
    work_dir = Path("/tmp/afriguard_job")
    out_dir = work_dir / "outputs"
    data_dir = work_dir / "data"
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    # Giải nén dữ liệu đính kèm (nếu có)
    if data_zip_bytes:
        with zipfile.ZipFile(io.BytesIO(data_zip_bytes), "r") as zf:
            zf.extractall(data_dir)

    script_path = work_dir / script_name
    script_path.write_text(script_code, encoding="utf-8")

    # Thiết lập biến môi trường cho script con
    run_env = os.environ.copy()
    run_env["OUTPUT_DIR"] = str(out_dir)
    run_env["DATA_DIR"] = str(data_dir)
    run_env["VOL_DIR"] = "/vol"
    run_env["RUN_ID"] = run_id
    run_env["PYTHONUNBUFFERED"] = "1"
    run_env.update(env_vars)

    print(f"[Modal] Run ID   : {run_id}")
    print(f"[Modal] GPU spec : {GPU_SPEC}")
    print(f"[Modal] Script   : {script_name} {' '.join(script_args)}")
    print(f"[Modal] DATA_DIR : {data_dir} | OUTPUT_DIR : {out_dir} | VOL_DIR : /vol")
    sys.stdout.flush()

    proc = subprocess.Popen(
        [sys.executable, str(script_path), *script_args],
        cwd=str(work_dir),
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    log_lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        log_lines.append(line)
    ret = proc.wait()

    # Lưu log vào output để kéo về máy cùng kết quả
    (out_dir / "modal_run.log").write_text("".join(log_lines), encoding="utf-8")

    # Đóng gói toàn bộ file trong OUTPUT_DIR (trừ file quá lớn > 500MB nên lưu ở /vol)
    vol_out = Path("/vol") / "outputs" / run_id
    vol_out.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    packed_files = []
    skipped_large = []
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in out_dir.rglob("*"):
            if not fp.is_file():
                continue
            rel = fp.relative_to(out_dir).as_posix()
            # Copy bản sao lên Volume
            dest = vol_out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(fp.read_bytes())
            # Nếu nhỏ hơn 500MB thì trả thẳng về máy qua return bytes
            if fp.stat().st_size <= 500 * 1024 * 1024:
                zf.write(fp, rel)
                packed_files.append(rel)
            else:
                skipped_large.append(rel)
    volume.commit()

    return {
        "returncode": ret,
        "run_id": run_id,
        "gpu": GPU_SPEC,
        "packed_files": packed_files,
        "skipped_large_on_volume": skipped_large,
        "output_zip_bytes": buf.getvalue(),
        "volume_path": f"outputs/{run_id}",
    }


@app.local_entrypoint()
def main(
    script: str,
    args: str = "",
    data_dir: str = "",
    out_dir: str = "",
    run_name: str = "",
    hf_token_env: str = "HF_TOKEN",
):
    script_path = Path(script).resolve()
    if not script_path.exists():
        raise FileNotFoundError(f"Không tìm thấy script: {script_path}")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = run_name.strip() or script_path.stem
    run_id = f"{tag}_{stamp}"

    local_out_root = Path(out_dir).resolve() if out_dir else Path(
        CFG.get("local_outputs_dir", str(HERE / "outputs"))
    ) / "modal"
    local_out = local_out_root / run_id
    local_out.mkdir(parents=True, exist_ok=True)

    data_zip_bytes = None
    if data_dir:
        dd = Path(data_dir).resolve()
        if not dd.exists():
            raise FileNotFoundError(f"Không tìm thấy data_dir: {dd}")
        print(f"[Local] Đang nén dữ liệu gửi lên Modal: {dd} ...")
        data_zip_bytes = _zip_local_dir(dd)
        print(f"[Local] Kích thước dữ liệu nén: {len(data_zip_bytes)/1e6:.2f} MB")

    env_vars = {}
    if hf_token_env and os.environ.get(hf_token_env):
        env_vars["HF_TOKEN"] = os.environ[hf_token_env]

    script_args = args.split() if args.strip() else []
    print(f"[Local] Gửi job '{run_id}' lên Modal (GPU={GPU_SPEC}, CPU={CPU_SPEC}, RAM={MEM_SPEC}MB, Timeout={TIMEOUT_SEC}s)...")
    result = run_job_remote.remote(
        script_name=script_path.name,
        script_code=script_path.read_text(encoding="utf-8"),
        script_args=script_args,
        data_zip_bytes=data_zip_bytes,
        run_id=run_id,
        env_vars=env_vars,
    )

    zip_bytes = result["output_zip_bytes"]
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        zf.extractall(local_out)

    print("\n" + "=" * 60)
    print(f"[Local] Hoàn tất! Return code = {result['returncode']}")
    print(f"[Local] Kết quả đã lưu về máy : {local_out}")
    print(f"[Local] Danh sách file        : {result['packed_files']}")
    if result["skipped_large_on_volume"]:
        print(
            f"[Local] File >500MB giữ trên Modal Volume '{VOL_NAME}' "
            f"tại '{result['volume_path']}': {result['skipped_large_on_volume']}"
        )
        print(
            f"        Tải về bằng: python -m modal volume get {VOL_NAME} "
            f"{result['volume_path']} \"{local_out}\""
        )
    print("=" * 60)

    if result["returncode"] != 0:
        sys.exit(result["returncode"])
