"""
Kaggle Cloud GPU Runner cho AfriGuard Shared Task.

Hỗ trợ:
  - Tạo khung job Kaggle notebook/script ngay trên máy (init)
  - Đẩy notebook + tùy chỉnh GPU/accelerator/internet/timeout/datasets (push)
  - Theo dõi trạng thái chạy (status) & đợi chạy xong (wait)
  - Kéo toàn bộ output + log về thư mục local trên máy (pull)
  - Upload/cập nhật dữ liệu private lên Kaggle Dataset (upload-data)
"""

import json
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "gpu_config.json").read_text(encoding="utf-8"))
K_CFG = CFG.get("kaggle", {})


def _run(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=check, text=True, capture_output=False)


def _slugify(name: str) -> str:
    s = re.sub(r"[^a-z0-9-]+", "-", name.strip().lower()).strip("-")
    return s or "afriguard-job"


def update_metadata(
    job_dir: Path,
    *,
    gpu: bool | None = None,
    tpu: bool | None = None,
    internet: bool | None = None,
    accelerator: str | None = None,
    datasets: list[str] | None = None,
    private: bool | None = None,
) -> dict:
    meta_path = job_dir / "kernel-metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))

    if gpu is not None:
        meta["enable_gpu"] = bool(gpu)
    if tpu is not None:
        meta["enable_tpu"] = bool(tpu)
    if internet is not None:
        meta["enable_internet"] = bool(internet)
    if private is not None:
        meta["is_private"] = bool(private)
    if accelerator is not None:
        if accelerator.lower() in ("none", "cpu", ""):
            meta["machine_shape"] = ""
            meta["enable_gpu"] = False
            meta["enable_tpu"] = False
        elif accelerator.lower().startswith("tpu"):
            meta["machine_shape"] = accelerator
            meta["enable_gpu"] = False
            meta["enable_tpu"] = True
        else:
            meta["machine_shape"] = accelerator
            meta["enable_gpu"] = True
            meta["enable_tpu"] = False
    if datasets is not None:
        meta["dataset_sources"] = datasets

    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def init_job(
    name: str,
    code_file: str | None = None,
    accelerator: str | None = None,
    datasets: list[str] | None = None,
) -> Path:
    username = K_CFG.get("username", "khanh002010")
    slug = _slugify(name)
    job_dir = HERE / "kaggle_jobs" / slug
    job_dir.mkdir(parents=True, exist_ok=True)

    acc = accelerator or K_CFG.get("default_accelerator", "NvidiaTeslaT4")
    enable_gpu = acc.lower() not in ("none", "cpu", "") and not acc.lower().startswith("tpu")
    enable_tpu = acc.lower().startswith("tpu")

    if code_file:
        src = Path(code_file).resolve()
        dst = job_dir / src.name
        if src != dst:
            dst.write_bytes(src.read_bytes())
        ktype = "notebook" if src.suffix.lower() == ".ipynb" else "script"
        code_name = dst.name
    else:
        code_name = f"{slug}.ipynb"
        ktype = "notebook"
        nb = {
            "cells": [
                {
                    "cell_type": "code",
                    "execution_count": None,
                    "metadata": {},
                    "outputs": [],
                    "source": [
                        "import os, json, torch\n",
                        "info = {\n",
                        "    'cuda_available': torch.cuda.is_available(),\n",
                        "    'device_count': torch.cuda.device_count(),\n",
                        "    'devices': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],\n",
                        "}\n",
                        "print(json.dumps(info, indent=2))\n",
                        "with open('/kaggle/working/result.json', 'w') as f:\n",
                        "    json.dump(info, f, indent=2)\n",
                    ],
                }
            ],
            "metadata": {
                "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                "language_info": {"name": "python", "version": "3.11"},
            },
            "nbformat": 4,
            "nbformat_minor": 5,
        }
        (job_dir / code_name).write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")

    meta = {
        "id": f"{username}/{slug}",
        "title": name,
        "code_file": code_name,
        "language": "python",
        "kernel_type": ktype,
        "is_private": True,
        "enable_gpu": enable_gpu,
        "enable_tpu": enable_tpu,
        "enable_internet": K_CFG.get("default_enable_internet", True),
        "machine_shape": "" if acc.lower() in ("none", "cpu") else acc,
        "dataset_sources": datasets or [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (job_dir / "kernel-metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[Kaggle] Đã tạo job mới tại: {job_dir}")
    print(f"         Kernel ID : {meta['id']}")
    print(f"         Accelerator: {meta['machine_shape'] or 'CPU'}")
    return job_dir


def push_job(
    job_dir: Path,
    accelerator: str | None = None,
    timeout: int | None = None,
    internet: bool | None = None,
    datasets: list[str] | None = None,
    wait: bool = False,
    pull_to: Path | None = None,
    poll_sec: int = 20,
):
    meta = update_metadata(
        job_dir,
        accelerator=accelerator,
        internet=internet,
        datasets=datasets,
    )
    kernel_id = meta["id"]
    acc = meta.get("machine_shape", "")
    cmd = [sys.executable, "-m", "kaggle", "kernels", "push", "-p", str(job_dir)]
    if timeout:
        cmd += ["-t", str(int(timeout))]
    if acc:
        cmd += ["--accelerator", acc]

    print(f"[Kaggle] Push kernel: {kernel_id} | accelerator={acc or 'CPU'} | internet={meta.get('enable_internet')}")
    _run(cmd, check=True)

    if wait:
        wait_and_pull(kernel_id, pull_to=pull_to, poll_sec=poll_sec)


def get_status(kernel_id: str) -> str:
    res = subprocess.run(
        [sys.executable, "-m", "kaggle", "kernels", "status", kernel_id],
        text=True,
        capture_output=True,
    )
    out = (res.stdout + res.stderr).strip()
    print(out)
    return out


def pull_output(kernel_id: str, out_dir: Path | None = None) -> Path:
    slug = kernel_id.split("/")[-1]
    target = out_dir or (Path(CFG.get("local_outputs_dir", str(HERE / "outputs"))) / "kaggle" / slug)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[Kaggle] Đang tải output của '{kernel_id}' về: {target}")
    _run([sys.executable, "-m", "kaggle", "kernels", "output", kernel_id, "-p", str(target)], check=True)
    print(f"[Kaggle] Hoàn tất tải kết quả về máy: {target}")
    return target


def wait_and_pull(kernel_id: str, pull_to: Path | None = None, poll_sec: int = 20):
    print(f"[Kaggle] Theo dõi trạng thái '{kernel_id}' (mỗi {poll_sec}s)...")
    while True:
        txt = get_status(kernel_id).lower()
        if "complete" in txt or "error" in txt or "cancel" in txt:
            break
        time.sleep(poll_sec)
    pull_output(kernel_id, pull_to)


def upload_dataset(data_dir: Path, slug: str | None = None, title: str | None = None, update: bool = False):
    username = K_CFG.get("username", "khanh002010")
    ds_id = slug or K_CFG.get("dataset_slug", f"{username}/afriguard-data")
    if "/" not in ds_id:
        ds_id = f"{username}/{_slugify(ds_id)}"
    ds_title = title or ds_id.split("/")[-1]

    meta_path = data_dir / "dataset-metadata.json"
    meta = {
        "title": ds_title,
        "id": ds_id,
        "licenses": [{"name": "other"}],
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    if update:
        cmd = [
            sys.executable, "-m", "kaggle", "datasets", "version",
            "-p", str(data_dir), "-m", "Update AfriGuard data", "--dir-mode", "zip",
        ]
    else:
        cmd = [
            sys.executable, "-m", "kaggle", "datasets", "create",
            "-p", str(data_dir), "--dir-mode", "zip",
        ]
    print(f"[Kaggle] {'Cập nhật' if update else 'Tạo mới'} private dataset: {ds_id}")
    _run(cmd, check=True)
