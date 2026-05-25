"""
Đọc ``max_length`` CodeBERT đã chốt — không hardcode 256 trong từng script.

Thứ tự ưu tiên (``resolve_max_length``):
  1. ``--max_length`` trên CLI (nếu truyền)
  2. ``runs/codebert/metrics.json`` → ``hyperparams.max_length`` (sau train)
  3. ``metadata/codebert_max_length.json`` → ``max_length_chosen`` (sau survey_token_lengths)
  4. ``FALLBACK_UNCONFIGURED`` (256) + cảnh báo — chạy ``scripts/survey_token_lengths.py`` trước
"""

from __future__ import annotations

import json
from pathlib import Path

CONFIG_FILENAME = "codebert_max_length.json"
FALLBACK_UNCONFIGURED = 256


def _read_from_metrics(metrics_path: Path) -> int | None:
    if not metrics_path.is_file():
        return None
    with open(metrics_path, encoding="utf-8") as f:
        hp = json.load(f).get("hyperparams") or {}
    if "max_length" in hp:
        return int(hp["max_length"])
    return None


def _read_from_metadata_config(metadata_dir: Path) -> int | None:
    cfg_path = metadata_dir / CONFIG_FILENAME
    if not cfg_path.is_file():
        return None
    with open(cfg_path, encoding="utf-8") as f:
        data = json.load(f)
    if "max_length_chosen" in data:
        return int(data["max_length_chosen"])
    if "max_length_recommended" in data:
        return int(data["max_length_recommended"])
    return None


def resolve_max_length(
    cli_value: int | None = None,
    *,
    metadata_dir: Path | str | None = None,
    metrics_path: Path | str | None = None,
) -> tuple[int, str]:
    """
    Returns:
        (max_length, source_description)
    """
    if cli_value is not None:
        return int(cli_value), "CLI --max_length"

    if metrics_path is not None:
        v = _read_from_metrics(Path(metrics_path))
        if v is not None:
            return v, f"metrics: {Path(metrics_path)}"

    if metadata_dir is not None:
        v = _read_from_metadata_config(Path(metadata_dir))
        if v is not None:
            return v, f"metadata/{CONFIG_FILENAME}"

    src = (
        f"fallback {FALLBACK_UNCONFIGURED} "
        f"(missing {CONFIG_FILENAME}; run scripts/survey_token_lengths.py)"
    )
    print(f"WARN codebert max_length: {src}")
    return FALLBACK_UNCONFIGURED, src


def metrics_path_for_model_dir(model_dir: Path) -> Path:
    """``runs/codebert/best_model`` → ``runs/codebert/metrics.json``."""
    model_dir = model_dir.resolve()
    if model_dir.name == "best_model":
        return model_dir.parent / "metrics.json"
    return model_dir / "metrics.json"
