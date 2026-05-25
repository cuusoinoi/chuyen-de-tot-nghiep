"""
Gộp ma trận nhầm lẫn (confusion matrix) của từng nhánh để so sánh trong luận văn.

Đọc runs/*/metrics.json (sau khi đã train CodeBERT, GCN-RFEMLP, Fusion).
Tạo ảnh 1×3 cạnh nhau + báo cáo markdown.

Usage:
  python scripts/plot_confusion_matrices.py
  python scripts/plot_confusion_matrices.py --repo-root "D:\\Chuyen de tot nghiep"
  python scripts/plot_confusion_matrices.py --include-gcn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parent.parent
_SRC = _REPO / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from class_config import resolve_class_config  # noqa: E402
from eval.plot_confusion import (  # noqa: E402
    diagonal_accuracy,
    extract_confusion_matrix,
    load_metrics,
    plot_confusion_grid,
    resolve_labels,
    save_branch_confusion_png,
)


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.relative_to(base))
    except ValueError:
        return str(path)


def _default_branches(fusion_dir: str) -> list[tuple[str, str]]:
    fusion_dir = fusion_dir.strip().strip("/\\")
    return [
        ("CodeBERT", "runs/codebert/metrics.json"),
        ("GCN → RFEMLP", "runs/gcn_rfemlp/metrics.json"),
        ("Fusion", f"runs/{fusion_dir}/metrics.json"),
    ]


OPTIONAL_GCN_CANDIDATES = ("gcn_joern", "gcn")


def _fmt_acc(acc: float) -> str:
    return f"{acc * 100:.2f}%"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Vẽ confusion matrix từng nhánh + ảnh gộp so sánh",
    )
    parser.add_argument("--repo-root", type=Path, default=None)
    parser.add_argument(
        "--include-gcn",
        action="store_true",
        help="Thêm panel GCN-only (runs/gcn) — mặc định chỉ 3 nhánh chính",
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=None,
        help="Thư mục metadata (label_map, num_classes). Mặc định: <repo>/metadata",
    )
    parser.add_argument(
        "--fusion-dir",
        type=str,
        default="fusion",
        help="Thư mục run Fusion (vd fusion, fusion_no_smote).",
    )
    parser.add_argument(
        "--gcn-run",
        type=str,
        default="gcn_joern",
        help="Thư mục GCN khi --include-gcn (fallback gcn).",
    )
    args = parser.parse_args()

    repo = (args.repo_root or _REPO).resolve()
    metadata_dir = (args.metadata_dir or repo / "metadata").resolve()
    reports = repo / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    cfg = resolve_class_config(metadata_dir=metadata_dir)
    class_labels = resolve_labels(cfg, metadata_dir)

    branches = list(_default_branches(args.fusion_dir))
    if args.include_gcn:
        gcn_run = args.gcn_run.strip().strip("/\\")
        gcn_rel = None
        for name in (gcn_run, *OPTIONAL_GCN_CANDIDATES):
            rel = f"runs/{name}/metrics.json"
            if (repo / rel).is_file():
                gcn_rel = rel
                break
        if gcn_rel is None:
            gcn_rel = f"runs/{gcn_run}/metrics.json"
        branches.insert(1, ("GCN-only", gcn_rel))

    panels: list[tuple[str, list]] = []
    md_lines = [
        "# Ma trận nhầm lẫn — so sánh các nhánh",
        "",
        f"Số lớp: **{cfg.num_classes}** (nguồn nhãn: `{cfg.source}`).",
        "",
        "## Ảnh gộp (dễ đối chiếu)",
        "",
        "| File | Mô tả |",
        "|---|---|",
    ]

    branch_rows: list[dict[str, Any]] = []

    for display_name, rel_path in branches:
        metrics_path = repo / rel_path
        data = load_metrics(metrics_path)
        cm = extract_confusion_matrix(data)
        row: dict[str, Any] = {
            "branch": display_name,
            "metrics": _rel(metrics_path, repo),
            "status": "ok",
            "accuracy": None,
            "png_counts": None,
            "png_normalized": None,
        }
        if cm is None:
            row["status"] = "missing confusion_matrix in metrics.json (chạy lại train nhánh này)"
            branch_rows.append(row)
            md_lines.append(f"- **{display_name}**: thiếu dữ liệu — `{row['metrics']}`")
            continue

        arr = np.asarray(cm)
        if arr.shape[0] != cfg.num_classes or arr.shape[1] != cfg.num_classes:
            row["status"] = (
                f"shape {arr.shape} ≠ num_classes {cfg.num_classes} — kiểm tra preset / metadata"
            )
            branch_rows.append(row)
            md_lines.append(f"- **{display_name}**: lỗi kích thước CM — `{row['metrics']}`")
            continue

        acc = diagonal_accuracy(arr)
        row["accuracy"] = round(acc, 4)
        run_dir = repo / "runs" / rel_path.split("/")[1]
        save_branch_confusion_png(arr.tolist(), run_dir, cfg, display_name)
        run_png_counts = run_dir / "confusion_matrix.png"
        run_png_norm = run_dir / "confusion_matrix_normalized.png"
        row["png_counts"] = _rel(run_png_counts, repo)
        row["png_normalized"] = _rel(run_png_norm, repo)

        title = f"{display_name}\nacc={_fmt_acc(acc)}"
        panels.append((title, arr.tolist()))
        branch_rows.append(row)

    counts_out = reports / "confusion_matrices_combined_counts.png"
    norm_out = reports / "confusion_matrices_combined_normalized.png"

    if panels:
        plot_confusion_grid(
            panels,
            class_labels,
            counts_out,
            suptitle="So sánh confusion matrix (test)",
            normalize=False,
            ncol=len(panels),
        )
        plot_confusion_grid(
            panels,
            class_labels,
            norm_out,
            suptitle="So sánh confusion matrix (test)",
            normalize=True,
            ncol=len(panels),
        )
        md_lines.append(f"| `{_rel(counts_out, repo)}` | Số mẫu — các nhánh cạnh nhau |")
        md_lines.append(f"| `{_rel(norm_out, repo)}` | Chuẩn hóa theo hàng (%) — dễ so sánh lớp hiếm |")
    else:
        md_lines.append("_Chưa có nhánh nào có confusion_matrix trong metrics.json._")

    md_lines += [
        "",
        "## Từng nhánh (file riêng trong `runs/`)",
        "",
        "| Nhánh | Accuracy (test) | metrics.json | confusion_matrix.png |",
        "|---|---:|---|---|",
    ]
    for row in branch_rows:
        acc_s = _fmt_acc(row["accuracy"]) if row.get("accuracy") is not None else "-"
        png = row.get("png_counts") or "-"
        note = "" if row.get("status") == "ok" else f" ({row['status']})"
        md_lines.append(
            f"| {row['branch']}{note} | {acc_s} | `{row['metrics']}` | `{png}` |"
        )

    md_lines += [
        "",
        "## Cách đọc",
        "",
        "- **Hàng** = nhãn thật (ground truth), **cột** = nhãn dự đoán.",
        "- Ảnh **chuẩn hóa theo hàng**: mỗi ô = % trong lớp thật đó (recall từng lớp trên đường chéo).",
        "- So sánh nhánh: xem lớp nào bị nhầm sang lớp nào (ô ngoài đường chéo).",
        "",
        "## Lệnh tạo lại",
        "",
        "```bash",
        "python scripts/plot_confusion_matrices.py --repo-root .",
        "```",
        "",
    ]

    md_path = reports / "confusion_matrices_comparison.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    # JSON tóm tắt cho tooling khác
    summary_path = reports / "confusion_matrices_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "num_classes": cfg.num_classes,
                "branches": branch_rows,
                "combined_counts_png": _rel(counts_out, repo) if panels else None,
                "combined_normalized_png": _rel(norm_out, repo) if panels else None,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    print(f"Saved: {md_path}")
    if panels:
        print(f"Saved: {counts_out}")
        print(f"Saved: {norm_out}")
    print(f"Saved: {summary_path}")
    for row in branch_rows:
        st = row.get("status", "")
        acc = row.get("accuracy")
        acc_s = _fmt_acc(acc) if acc is not None else "-"
        line = f"  {row['branch']:<16}  acc={acc_s}  {st}"
        try:
            print(line)
        except UnicodeEncodeError:
            print(line.encode("ascii", errors="replace").decode("ascii"))


if __name__ == "__main__":
    main()
