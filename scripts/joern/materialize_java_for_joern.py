"""
Materialize từng mẫu thành một file .java (compilation unit) để Joern parse.

Đọc snippet hoặc file gốc từ CSV:
  - unit=method → bọc class (`materialize_java_unit`)
  - unit=file   → giữ nguyên nội dung file (`materialize_java_file_unit`)
Slice / CPG: do Joern sau bước importCode.

Output:
  - Thư mục chứa *.java
  - joern_manifest.csv: sample_id,java_path,java_stem

Usage:
  python scripts/joern/materialize_java_for_joern.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_GRAPH = _ROOT / "src" / "graph"
if str(_GRAPH) not in sys.path:
    sys.path.insert(0, str(_GRAPH))

import code_pipeline  # noqa: E402


def read_code_text(row: dict) -> str | None:
    if row.get("unit") == "method" and row.get("snippet_path"):
        p = Path(row["snippet_path"])
    elif row.get("file_path"):
        p = Path(row["file_path"])
    else:
        return None
    if not p.exists():
        return None
    try:
        return p.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None


def main() -> None:
    argp = argparse.ArgumentParser(description="Materialize Java files for Joern")
    argp.add_argument(
        "--labels_csv",
        default=str(_ROOT / "metadata" / "labels_pipeline.csv"),
    )
    argp.add_argument(
        "--out_dir",
        default=str(_ROOT / "data" / "interim" / "joern_java"),
        help="Thư mục ghi các file .java",
    )
    args = argp.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "joern_manifest.csv"

    with open(args.labels_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    written = 0
    skipped = 0
    manifest_rows: list[dict] = []

    for r in rows:
        sid = r.get("sample_id", "")
        text = read_code_text(r)
        if not text or not text.strip():
            skipped += 1
            continue
        safe = "".join(c if c.isalnum() or c == "_" else "_" for c in sid)[:120]
        stem = f"_Joern_{safe}"
        java_path = out_dir / f"{stem}.java"
        if (r.get("unit") or "").strip().lower() == "file":
            unit = code_pipeline.materialize_java_file_unit(text)
        else:
            unit = code_pipeline.materialize_java_unit(sid, text.strip())
        if not unit.strip():
            skipped += 1
            continue
        java_path.write_text(unit, encoding="utf-8")
        manifest_rows.append(
            {
                "sample_id": sid,
                "java_path": str(java_path.resolve()),
                "java_stem": stem,
            }
        )
        written += 1

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "java_path", "java_stem"])
        w.writeheader()
        w.writerows(manifest_rows)

    print(f"Wrote {written} Java files under {out_dir}")
    print(f"Manifest: {manifest_path}")
    print(f"Skipped: {skipped}")


if __name__ == "__main__":
    main()
