"""
Bước 9.4: Kiểm tra CPG JSON đã có (từ Joern).

Repo không còn dựng CPG bằng tree-sitter. Luồng chuẩn:
  1. `python scripts/joern/materialize_java_for_joern.py`
  2. Parse + xuất DOT trong Joern (`scripts/joern/export_method_cpg14.sc`)
  3. `python scripts/joern/convert_joern_dots_to_cpg_json.py ...`

Script này:
  - Đối chiếu `labels_all_with_split.csv` với `data/interim/cpg/<sample_id>.json`
  - Ghi báo cáo mẫu thiếu / JSON lỗi / graph rỗng
  - Kiểm tra chất lượng: tỷ lệ nút type UNKNOWN (bắt lỗi convert DOT sai format)

Usage:
  python src/graph/build_cpg.py
  python src/graph/build_cpg.py --out_dir D:\\path\\to\\cpg
  python src/graph/build_cpg.py --strict
"""

from __future__ import annotations

import csv
import json
import argparse
import sys
from pathlib import Path

UNKNOWN_TYPE = "UNKNOWN"


def _is_unknown_node(node: dict) -> bool:
    t = (node.get("type") or "").strip()
    return not t or t.upper() == UNKNOWN_TYPE


def _quality_stats(nodes: list) -> tuple[int, int, int]:
    """Trả về (num_nodes, num_unknown, num_distinct_types)."""
    if not nodes:
        return 0, 0, 0
    types = {(n.get("type") or "").strip() or UNKNOWN_TYPE for n in nodes}
    unknown = sum(1 for n in nodes if _is_unknown_node(n))
    return len(nodes), unknown, len(types)


def _configure_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, OSError, ValueError):
            pass


def main():
    _configure_stdout()
    argp = argparse.ArgumentParser(
        description="Verify Joern CPG JSON exists for each sample in labels CSV",
    )
    argp.add_argument(
        "--labels_csv",
        default=r"D:\Chuyen de tot nghiep\metadata\labels_all_with_split.csv",
    )
    argp.add_argument(
        "--out_dir",
        default=r"D:\Chuyen de tot nghiep\data\interim\cpg",
        help="Thư mục chứa <sample_id>.json từ convert_joern_dots_to_cpg_json.py",
    )
    argp.add_argument(
        "--report_dir",
        default=r"D:\Chuyen de tot nghiep\reports",
    )
    argp.add_argument(
        "--unknown-threshold",
        type=float,
        default=0.5,
        help="Cảnh báo/lỗi nếu một mẫu có tỷ lệ nút UNKNOWN >= ngưỡng này (mặc định 0.5)",
    )
    argp.add_argument(
        "--strict",
        action="store_true",
        help="Thoát mã 1 nếu chất lượng CPG kém (nhiều UNKNOWN — thường do convert DOT lỗi)",
    )
    args = argp.parse_args()

    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    with open(args.labels_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ok = 0
    missing = []
    invalid = []
    quality_rows: list[dict] = []
    global_types: set[str] = set()
    total_nodes = 0
    total_unknown = 0
    low_quality: list[dict] = []

    for r in rows:
        sid = r["sample_id"]
        path = out_dir / f"{sid}.json"
        if not path.exists():
            missing.append({"sample_id": sid, "error": "missing_json"})
            continue
        try:
            with open(path, encoding="utf-8") as jf:
                data = json.load(jf)
            nodes = data.get("nodes") or []
            edges = data.get("edges") or []
            if len(nodes) < 1:
                invalid.append({"sample_id": sid, "error": "empty_nodes"})
                continue
        except (json.JSONDecodeError, OSError) as e:
            invalid.append({"sample_id": sid, "error": f"read_error:{e}"})
            continue

        num_nodes, num_unknown, num_types = _quality_stats(nodes)
        unknown_ratio = num_unknown / num_nodes if num_nodes else 1.0
        for n in nodes:
            t = (n.get("type") or "").strip() or UNKNOWN_TYPE
            global_types.add(t)

        total_nodes += num_nodes
        total_unknown += num_unknown
        qrow = {
            "sample_id": sid,
            "num_nodes": num_nodes,
            "num_edges": len(edges),
            "num_unknown": num_unknown,
            "unknown_ratio": f"{unknown_ratio:.4f}",
            "num_types_in_file": num_types,
        }
        quality_rows.append(qrow)
        if unknown_ratio >= args.unknown_threshold:
            low_quality.append({**qrow, "error": "high_unknown_ratio"})
        ok += 1

    err_path = report_dir / "cpg_coverage_report.csv"
    with open(err_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "error"])
        w.writeheader()
        for row in missing + invalid:
            w.writerow(row)

    quality_path = report_dir / "cpg_quality_report.csv"
    if quality_rows:
        with open(quality_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_id",
                    "num_nodes",
                    "num_edges",
                    "num_unknown",
                    "unknown_ratio",
                    "num_types_in_file",
                ],
            )
            w.writeheader()
            w.writerows(quality_rows)

    global_unknown_ratio = total_unknown / total_nodes if total_nodes else 0.0
    low_quality_frac = len(low_quality) / ok if ok else 0.0

    print(f"CPG dir: {out_dir}")
    print(f"OK (readable, có nodes): {ok} / {len(rows)}")
    print(f"Missing file: {len(missing)}")
    print(f"Invalid JSON / empty: {len(invalid)}")
    print(f"Coverage report: {err_path}")
    if quality_rows:
        print(f"Quality report: {quality_path}")
    print()
    print("--- Chất lượng CPG (phát hiện convert DOT sai) ---")
    print(f"Distinct node types (toàn bộ OK): {len(global_types)}")
    print(
        f"Nút UNKNOWN: {total_unknown} / {total_nodes} "
        f"({global_unknown_ratio * 100:.1f}%)"
    )
    print(
        f"Mẫu có >= {args.unknown_threshold * 100:.0f}% UNKNOWN: "
        f"{len(low_quality)} / {ok} ({low_quality_frac * 100:.1f}%)"
    )

    quality_bad = False
    if global_unknown_ratio >= args.unknown_threshold:
        print(
            f"\nWARNING: >={args.unknown_threshold * 100:.0f}% nút toàn cục là UNKNOWN. "
            "Thường do convert_joern_dots_to_cpg_json.py chưa parse đúng label HTML của Joern. "
            "Chạy lại 9.3, không sang Bước 10."
        )
        quality_bad = True
    elif len(global_types) <= 2 and ok > 0:
        print(
            f"\nWARNING: Chỉ có {len(global_types)} loại node type — graph có thể đã convert sai. "
            "Kỳ vọng hàng chục loại (METHOD, CALL, IDENTIFIER, ...)."
        )
        quality_bad = True
    elif low_quality_frac >= 0.05 and ok > 0:
        print(
            f"\nWARNING: {len(low_quality)} mẫu có tỷ lệ UNKNOWN cao — xem {quality_path}"
        )
        quality_bad = True

    if not quality_bad and ok > 0:
        print("\nChất lượng CPG: OK (có thể sang Bước 10).")

    if missing or invalid:
        print("\nNếu thiếu / invalid: chạy chuỗi Joern trong scripts/joern/README.md")

    if args.strict and (missing or invalid or quality_bad):
        sys.exit(1)


if __name__ == "__main__":
    main()
