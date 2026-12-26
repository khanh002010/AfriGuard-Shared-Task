"""Script demo kiểm tra GPU trên Modal.com và tự trả kết quả JSON về máy local."""

import json
import os
from pathlib import Path
import torch


def main():
    out_dir = Path(os.environ.get("OUTPUT_DIR", "outputs"))
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = Path(os.environ.get("DATA_DIR", "data"))

    info = {
        "backend": "modal",
        "run_id": os.environ.get("RUN_ID", ""),
        "cuda_available": torch.cuda.is_available(),
        "device_count": torch.cuda.device_count(),
        "devices": [
            {
                "name": torch.cuda.get_device_name(i),
                "total_mem_gb": round(torch.cuda.get_device_properties(i).total_memory / 1e9, 2),
            }
            for i in range(torch.cuda.device_count())
        ],
        "data_files": sorted(str(p.relative_to(data_dir)) for p in data_dir.rglob("*") if p.is_file())[:20]
        if data_dir.exists()
        else [],
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))
    (out_dir / "gpu_check_result.json").write_text(
        json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
