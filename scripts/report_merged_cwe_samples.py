"""
Báo cáo số mẫu theo từng CWE **sau bước 5 (hoặc 6)** — đã gộp Juliet + SARD và làm sạch.

Khác `scan_owasp2025_coverage.py`: scan đếm từ manifest / quét thư mục Juliet **trước** merge;
script này đếm **từng dòng** trong `labels_all_clean.csv` (hoặc `labels_all_with_split.csv`).

Cột tương thích tinh thần với `reports/owasp2025_cwe_coverage.csv`:
  cwe_id, cwe_num, owasp_2025, vuln_class,
  merged_juliet_samples, merged_sard_samples, merged_total_samples,
  merged_vuln_samples, merged_safe_samples

Mặc định: một dòng cho mỗi CWE trong `TARGET_CWES_OWASP2025_JAVA` (preset OWASP 2025);
merged_total=0 nếu sau merge không còn mẫu nào.

Usage:
  python scripts/report_merged_cwe_samples.py
  python scripts/report_merged_cwe_samples.py --labels_csv metadata/labels_all_with_split.csv
  python scripts/report_merged_cwe_samples.py --only_nonzero
"""

from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from owasp2025_a01_a05_targets import (
    CWE_TO_OWASP_2025,
    TARGET_CWES_OWASP2025_JAVA,
    vuln_class_for_cwe,
)


def _norm_cwe_num(raw: str) -> str | None:
    s = (raw or "").strip().upper()
    if s.startswith("CWE-"):
        s = s[4:].strip()
    if not s.isdigit():
        return None
    return str(int(s))


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Thống kê mẫu/CWE sau merge (labels_all_clean / with_split)",
    )
    parser.add_argument(
        "--labels_csv",
        type=Path,
        default=repo / "metadata" / "labels_all_clean.csv",
        help="Sau bước 5 hoặc 6 (cùng số mẫu/CWE nếu chỉ thêm cột split)",
    )
    parser.add_argument("--report_dir", type=Path, default=repo / "reports")
    parser.add_argument(
        "--only_nonzero",
        action="store_true",
        help="Chỉ ghi CWE có merged_total_samples > 0",
    )
    args = parser.parse_args()

    path = Path(args.labels_csv)
    if not path.is_file():
        print(f"Lỗi: không có file {path} (chạy bước 5 merge trước).", file=sys.stderr)
        raise SystemExit(1)

    target = set(TARGET_CWES_OWASP2025_JAVA)
    # cwe_num -> counts
    st: dict[str, dict[str, int]] = defaultdict(
        lambda: {
            "juliet": 0,
            "sard": 0,
            "vuln": 0,
            "safe": 0,
            "total": 0,
        }
    )

    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cwe = _norm_cwe_num(row.get("cwe_id", ""))
            if cwe is None:
                continue
            s = st[cwe]
            s["total"] += 1
            src = (row.get("source") or "").strip().lower()
            if src == "juliet":
                s["juliet"] += 1
            elif src == "sard":
                s["sard"] += 1
            try:
                lid = int(str(row.get("label_id", "")).strip())
            except ValueError:
                lid = -1
            lstr = (row.get("label_str") or "").strip().lower()
            if lid == 0 or lstr == "safe":
                s["safe"] += 1
            else:
                s["vuln"] += 1

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    out_csv = report_dir / "owasp2025_merged_cwe_samples.csv"

    rows_out = []
    for cwe in sorted(target, key=lambda x: int(x)):
        s = st.get(
            cwe,
            {"juliet": 0, "sard": 0, "vuln": 0, "safe": 0, "total": 0},
        )
        tot = s["total"]
        if args.only_nonzero and tot == 0:
            continue
        rows_out.append({
            "cwe_id": f"CWE-{cwe}",
            "cwe_num": cwe,
            "owasp_2025": CWE_TO_OWASP_2025.get(cwe, ""),
            "vuln_class": vuln_class_for_cwe(cwe),
            "merged_juliet_samples": s["juliet"],
            "merged_sard_samples": s["sard"],
            "merged_total_samples": tot,
            "merged_vuln_samples": s["vuln"],
            "merged_safe_samples": s["safe"],
        })

    fieldnames = [
        "cwe_id", "cwe_num", "owasp_2025", "vuln_class",
        "merged_juliet_samples", "merged_sard_samples", "merged_total_samples",
        "merged_vuln_samples", "merged_safe_samples",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows_out)

    print(f"Input:  {path} ({path.stat().st_size // 1024} KiB)")
    print(f"Written: {out_csv} ({len(rows_out)} rows)")
    nz = sum(1 for r in rows_out if int(r["merged_total_samples"]) > 0)
    print(f"CWE có ít nhất 1 mẫu sau merge: {nz} / {len(rows_out)}")


if __name__ == "__main__":
    main()
