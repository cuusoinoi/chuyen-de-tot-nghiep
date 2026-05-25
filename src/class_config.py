"""
Số lớp và map nhãn — nguồn sự thật: metadata/num_classes.json + label_map.json (sau balance_and_report).

Fallback mặc định: preset OWASP 2025 (`build_class_to_id()` → 12 lớp).
Preset cũ 14 lớp: `--preset legacy_14` hoặc `--num_classes 14`.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_METADATA_DIR = REPO_ROOT / "metadata"
_SCRIPTS_DIR = REPO_ROOT / "scripts"


def _import_targets():
    if str(_SCRIPTS_DIR) not in sys.path:
        sys.path.insert(0, str(_SCRIPTS_DIR))
    from owasp2025_a01_a05_targets import (  # noqa: WPS433
        build_class_to_id,
        build_class_to_id_legacy,
    )

    return build_class_to_id, build_class_to_id_legacy


@dataclass(frozen=True)
class ClassConfig:
    num_classes: int
    id_to_class: dict[int, str]
    source: str

    @property
    def label_map(self) -> dict[str, str]:
        return {str(k): v for k, v in self.id_to_class.items()}

    def class_names(self) -> list[str]:
        return [self.id_to_class[i] for i in range(self.num_classes)]


def _from_class_to_id_map(class_to_id: dict[str, int], source: str) -> ClassConfig:
    id_to_class = {int(v): str(k) for k, v in class_to_id.items()}
    n = max(id_to_class) + 1 if id_to_class else 0
    for i in range(n):
        id_to_class.setdefault(i, f"label_{i}")
    return ClassConfig(num_classes=n, id_to_class=id_to_class, source=source)


def default_owasp2025_config() -> ClassConfig:
    build_class_to_id, _ = _import_targets()
    return _from_class_to_id_map(build_class_to_id(), "owasp2025_a01_a05 (code default)")


def legacy_14_config() -> ClassConfig:
    _, build_legacy = _import_targets()
    return _from_class_to_id_map(build_legacy(), "legacy_14 (code default)")


def resolve_class_config(
    metadata_dir: Path | str | None = None,
    *,
    num_classes: int | None = None,
    num_classes_json: Path | str | None = None,
    label_map_json: Path | str | None = None,
    preset: str = "owasp2025",
) -> ClassConfig:
    """
    Trả về ClassConfig cho train/inference.

    Thứ tự ưu tiên:
      1. --num_classes (CLI)
      2. num_classes.json
      3. preset owasp2025 / legacy_14 trong code
    label_map.json bổ sung tên lớp; nếu thiếu → fill từ preset.
    """
    meta = Path(metadata_dir) if metadata_dir else DEFAULT_METADATA_DIR
    nc_path = Path(num_classes_json) if num_classes_json else meta / "num_classes.json"
    lm_path = Path(label_map_json) if label_map_json else meta / "label_map.json"

    if num_classes is not None:
        n = int(num_classes)
        src = f"--num_classes={n}"
    elif nc_path.is_file():
        data = json.loads(nc_path.read_text(encoding="utf-8"))
        n = int(data["num_classes"])
        src = str(nc_path)
    elif preset == "legacy_14":
        cfg = legacy_14_config()
        n = cfg.num_classes
        src = cfg.source
    else:
        cfg = default_owasp2025_config()
        n = cfg.num_classes
        src = cfg.source
        if not nc_path.is_file():
            print(
                f"Note: chưa có {nc_path} — dùng {src} (num_classes={n}). "
                "Chạy scripts/balance_and_report.py sau khi có labels."
            )

    id_to_class: dict[int, str] = {}
    if lm_path.is_file():
        raw = json.loads(lm_path.read_text(encoding="utf-8"))
        id_to_class = {int(k): str(v) for k, v in raw.items()}
        src = f"{src} + {lm_path.name}"

    if preset == "legacy_14" and num_classes is None and not nc_path.is_file():
        base = legacy_14_config().id_to_class
    elif not id_to_class:
        base = default_owasp2025_config().id_to_class
    else:
        base = {}

    for i in range(n):
        id_to_class.setdefault(i, base.get(i, f"label_{i}"))

    return ClassConfig(num_classes=n, id_to_class=id_to_class, source=src)


def add_class_config_args(parser: argparse.ArgumentParser) -> None:
    """Cờ CLI thống nhất cho các script train/inference."""
    parser.add_argument(
        "--metadata_dir",
        type=Path,
        default=None,
        help=f"Thư mục metadata (mặc định: {DEFAULT_METADATA_DIR})",
    )
    parser.add_argument(
        "--num_classes",
        type=int,
        default=None,
        help="Ghi đè số lớp (mặc định đọc num_classes.json hoặc OWASP 2025).",
    )
    parser.add_argument("--num_classes_json", type=Path, default=None)
    parser.add_argument("--label_map_json", type=Path, default=None)
    parser.add_argument(
        "--class_preset",
        choices=("owasp2025", "legacy_14"),
        default="owasp2025",
        help="Fallback khi thiếu num_classes.json (mặc định owasp2025 = 12 lớp).",
    )


def class_config_from_args(args: argparse.Namespace) -> ClassConfig:
    meta = Path(args.metadata_dir) if getattr(args, "metadata_dir", None) else DEFAULT_METADATA_DIR
    preset = getattr(args, "class_preset", "owasp2025")
    if preset == "legacy_14":
        preset_key = "legacy_14"
    else:
        preset_key = "owasp2025"
    return resolve_class_config(
        meta,
        num_classes=getattr(args, "num_classes", None),
        num_classes_json=getattr(args, "num_classes_json", None),
        label_map_json=getattr(args, "label_map_json", None),
        preset=preset_key,
    )


def load_class_weights(
    path: Path | str | None,
    num_classes: int,
) -> list[float] | None:
    if not path:
        return None
    with open(path, encoding="utf-8") as f:
        cw = json.load(f)
    return [float(cw[str(i)]) for i in range(num_classes)]
