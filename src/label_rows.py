"""
Chọn file nhãn mặc định cho downstream (CodeBERT JSONL, PyG, RFEMLP, fusion).

`metadata/labels_pipeline.csv` do `scripts/balance_and_report.py` tạo:
train + val + test (thứ tự cố định). Mặc định **không** lặp dòng CSV; xem `pipeline_meta.json`.
"""

from __future__ import annotations

import json
from pathlib import Path


def default_labels_csv(metadata_dir: Path) -> Path:
    """Ưu tiên `labels_pipeline.csv` nếu đã chạy balance_and_report; không thì split gốc."""
    pipeline = metadata_dir / "labels_pipeline.csv"
    split_only = metadata_dir / "labels_all_with_split.csv"
    return pipeline if pipeline.exists() else split_only


def load_pipeline_meta(metadata_dir: Path) -> dict | None:
    path = metadata_dir / "pipeline_meta.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))
