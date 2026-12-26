# -*- coding: utf-8 -*-
r"""
Chạy song song 2 notebook AfriqueQwen3.5-4B-50Langs-Instruct-v1 (Pipeline 3)
trên GPU mạnh nhất của Modal.com (B300 -> B200 -> H200 -> H100 fallback).

Output kéo về máy (tối giản đúng 2 thứ mỗi run):
  d:\VS CODE\AfriGuard\output\modal\pipeline3_afrique_qwen35_4b_no_feature\
      checkpoint\
      results.csv
  d:\VS CODE\AfriGuard\output\modal\pipeline3_afrique_qwen35_4b_length+punct\
      checkpoint\
      results.csv

Cách chạy:
  python -m modal run cloud_runners/run_qwen35_p3_modal.py
"""
import io
import json
import os
import sys
import time
import zipfile
from pathlib import Path

import modal

WORKSPACE = Path(r"d:\VS CODE\AfriGuard")
LOCAL_OUT_ROOT = WORKSPACE / "output" / "modal"

# Thứ tự GPU mạnh nhất trên Modal (tự động fallback nếu GPU đứng trước hết slot)
RAW_GPU_SPEC = os.environ.get("MODAL_GPU_LIST", "B300,B200,H200,H100").strip()
GPU_SPEC = [g.strip() for g in RAW_GPU_SPEC.split(",") if g.strip()]
if len(GPU_SPEC) == 1:
    GPU_SPEC = GPU_SPEC[0]

APP_NAME = "afriguard-afrique-qwen35-p3"
VOL_NAME = "afriguard-workspace-vol"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.6.0",
        "transformers>=5.2.0",
        "peft>=0.17.0",
        "accelerate>=1.0.0",
        "bitsandbytes>=0.45.0",
        "safetensors",
        "sentencepiece",
        "huggingface_hub",
        "scikit-learn",
        "pandas",
        "numpy",
        "scipy",
        "nbformat",
    )
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


def _zip_paths(items: list[tuple[Path, str]]) -> bytes:
    """Nén danh sách (local_dir, arc_prefix) thành bytes."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for local_dir, prefix in items:
            for fp in local_dir.rglob("*"):
                if fp.is_file():
                    rel = fp.relative_to(local_dir).as_posix()
                    arc = f"{prefix}/{rel}" if prefix else rel
                    zf.write(fp, arc)
    return buf.getvalue()


@app.function(
    image=image,
    gpu=GPU_SPEC,
    cpu=8,
    memory=65536,      # 64 GB RAM (dư sức cho BF16 + CPU tensor packing)
    timeout=7200,      # 2 giờ (thực tế 1 fold trên B300/B200/H200/H100 chỉ vài phút!)
    volumes={"/vol": volume},
)
def run_notebook_remote(
    run_name: str,
    nb_json_str: str,
    data_zip_bytes: bytes,
    env_vars: dict[str, str],
    folds_override: list[int] | None = None,
) -> dict:
    """Thực thi nguyên bản từng code cell của file .ipynb trên Modal GPU."""
    import nbformat
    import subprocess
    import torch

    t0 = time.time()
    work_dir = Path("/tmp/afriguard_nb_run") / run_name
    out_dir = work_dir / "out"
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Giải nén dataset
    with zipfile.ZipFile(io.BytesIO(data_zip_bytes), "r") as zf:
        zf.extractall(work_dir)

    # Parse notebook & gom thành script tuần tự (giữ nguyên 100% logic của notebook, bỏ qua cell cài pip!)
    nb = nbformat.reads(nb_json_str, as_version=4)
    script_parts = [
        "import os, sys\n",
        f"os.environ['OUT_DIR_OVERRIDE'] = {str(out_dir)!r}\n",
        "os.environ['TOKENIZERS_PARALLELISM'] = 'false'\n",
    ]
    if env_vars.get("HF_TOKEN"):
        script_parts.append(f"os.environ['HF_TOKEN'] = {env_vars['HF_TOKEN']!r}\n")

    code_idx = 0
    for cell in nb.cells:
        if cell.cell_type != "code":
            continue
        code_idx += 1
        src = cell.source
        if code_idx == 1:
            # Environment đã được cài sẵn trong Modal Image; chỉ in thông tin GPU
            script_parts.append(
                "import torch, transformers, peft, accelerate\n"
                "p = torch.cuda.get_device_properties(0) if torch.cuda.is_available() else None\n"
                "gpu_lbl = p.name if p else 'CPU'\n"
                "vram_lbl = (p.total_memory / 1024**3) if p else 0.0\n"
                "cc = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0,0)\n"
                "print(f'[Modal GPU] {gpu_lbl} | VRAM={vram_lbl:.2f} GB | CC={cc[0]}.{cc[1]} | torch={torch.__version__} | transformers={transformers.__version__} | peft={peft.__version__}', flush=True)\n"
            )
            continue
        if code_idx == 2 and folds_override is not None:
            src = src.replace("FOLDS_TO_TRAIN = [0]", f"FOLDS_TO_TRAIN = {folds_override!r}")
        script_parts.append(f"\n# ==================== NOTEBOOK CODE CELL {code_idx} ====================\n")
        script_parts.append(src)
        script_parts.append("\nprint(f'[DONE CELL {0}]', flush=True)\n".format(code_idx))

    driver_py = work_dir / f"driver_{run_name}.py"
    driver_py.write_text("\n".join(script_parts), encoding="utf-8")

    # Dùng HF cache trên /tmp (mạng Modal DC ~1-3 GB/s, tránh lock xung đột khi 2 container chạy song song)
    run_env = os.environ.copy()
    run_env["PYTHONUNBUFFERED"] = "1"
    run_env["HF_HOME"] = "/tmp/hf_cache"
    run_env.update(env_vars)

    print(f"\n[Modal:{run_name}] START | GPU={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}", flush=True)
    proc = subprocess.Popen(
        [sys.executable, "-u", str(driver_py)],
        cwd=str(work_dir),
        env=run_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    log_tail = []
    for line in proc.stdout:
        print(f"[{run_name}] {line}", end="", flush=True)
        log_tail.append(line)
        if len(log_tail) > 200:
            log_tail.pop(0)
    ret = proc.wait()

    elapsed = round(time.time() - t0, 2)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2) if torch.cuda.is_available() else 0.0

    # Sao lưu vào Modal Volume & đóng gói CHỈ những file trong out_dir (checkpoint/ + results.csv)
    vol_out = Path("/vol") / "outputs" / run_name
    vol_out.mkdir(parents=True, exist_ok=True)

    packed_files = []
    skipped_large = []
    buf = io.BytesIO()
    total_bytes = 0
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(out_dir.rglob("*")):
            if not fp.is_file():
                continue
            rel = fp.relative_to(out_dir).as_posix()
            fbytes = fp.read_bytes()
            dest = vol_out / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(fbytes)
            total_bytes += len(fbytes)
            if total_bytes <= 700 * 1024 * 1024:
                zf.writestr(rel, fbytes)
                packed_files.append(rel)
            else:
                skipped_large.append(rel)
    volume.commit()

    print(f"[Modal:{run_name}] FINISH | rc={ret} | gpu={gpu_name} ({vram_gb} GB) | elapsed={elapsed}s | files={packed_files}", flush=True)
    return {
        "run_name": run_name,
        "returncode": ret,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "elapsed_sec": elapsed,
        "packed_files": packed_files,
        "skipped_large": skipped_large,
        "volume_path": f"outputs/{run_name}",
        "output_zip_bytes": buf.getvalue(),
        "log_tail": "".join(log_tail[-40:]),
    }


@app.local_entrypoint()
def main(folds: str = ""):
    folds_override = [int(x.strip()) for x in folds.split(",") if x.strip()] if folds.strip() else None

    jobs = [
        {
            "run_name": "pipeline3_afrique_qwen35_4b_no_feature",
            "nb_path": WORKSPACE / "notebook" / "no feature" / "pipeline 3_qwen3.5-4b_no_feature.ipynb",
            "data_items": [
                (WORKSPACE / "public_data_dev", "public_data_dev"),
                (WORKSPACE / "test", "test"),
            ],
        },
        {
            "run_name": "pipeline3_afrique_qwen35_4b_length+punct",
            "nb_path": WORKSPACE / "notebook" / "add feature" / "pipeline 3_qwen3.5-4b_length+punct.ipynb",
            "data_items": [
                (WORKSPACE / "add feature" / "length+punct", "length+punct"),
            ],
        },
    ]

    env_vars = {}
    if os.environ.get("HF_TOKEN"):
        env_vars["HF_TOKEN"] = os.environ["HF_TOKEN"]

    LOCAL_OUT_ROOT.mkdir(parents=True, exist_ok=True)
    print(f"[Local] GPU preference order: {GPU_SPEC}")
    print(f"[Local] Launching {len(jobs)} jobs IN PARALLEL on Modal...")

    handles = []
    for j in jobs:
        assert j["nb_path"].exists(), f"Missing notebook: {j['nb_path']}"
        nb_str = j["nb_path"].read_text(encoding="utf-8")
        print(f"  Packing dataset for {j['run_name']}...")
        data_bytes = _zip_paths(j["data_items"])
        print(f"  -> {len(data_bytes)/1e6:.2f} MB zipped")
        h = run_notebook_remote.spawn(
            run_name=j["run_name"],
            nb_json_str=nb_str,
            data_zip_bytes=data_bytes,
            env_vars=env_vars,
            folds_override=folds_override,
        )
        handles.append((j["run_name"], h))

    # Thu thập kết quả của cả 2 job
    summary = []
    for run_name, h in handles:
        res = h.get()
        local_dir = LOCAL_OUT_ROOT / run_name
        local_dir.mkdir(parents=True, exist_ok=True)
        if res["output_zip_bytes"]:
            with zipfile.ZipFile(io.BytesIO(res["output_zip_bytes"]), "r") as zf:
                zf.extractall(local_dir)
        summary.append({
            "run_name": run_name,
            "returncode": res["returncode"],
            "gpu_name": res["gpu_name"],
            "vram_gb": res["vram_gb"],
            "elapsed_sec": res["elapsed_sec"],
            "packed_files": res["packed_files"],
            "skipped_large": res["skipped_large"],
            "volume_path": res["volume_path"],
            "local_dir": str(local_dir),
        })
        if res["returncode"] != 0:
            print(f"\n[ERROR] {run_name} failed (rc={res['returncode']})!\n{res['log_tail']}")

    print("\n" + "=" * 72)
    print("MODAL PARALLEL RUN SUMMARY")
    print("=" * 72)
    for s in summary:
        print(json.dumps(s, indent=2, ensure_ascii=False))
        csv_p = Path(s["local_dir"]) / "results.csv"
        if csv_p.exists():
            print(f"\n--- {s['run_name']} / results.csv ---")
            print(csv_p.read_text(encoding="utf-8-sig"))
    if any(s["returncode"] != 0 for s in summary):
        sys.exit(1)
