"""
So sánh metric test giữa các nhánh đồ án multi-class (số lớp = num_classes trong metrics).

Đọc runs/*/metrics.json do train_codebert, train_gcn, train_rfemlp, train_fusion ghi ra.

Output:
  reports/compare_models.csv
  reports/compare_models.md

Usage:
  python scripts/build_compare_table.py
  python scripts/build_compare_table.py --repo-root "D:\\Chuyen de tot nghiep"

Pilot SQLi (2 lớp) dùng riêng: 00. pilot/scripts/build_compare_table_sqli.py
"""

from __future__ import annotations

import argparse
import csv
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
from eval.plot_confusion import extract_confusion_matrix  # noqa: E402


def _mean_macro_from_per_class(per_class: dict[str, dict] | None) -> tuple[float | None, float | None]:
    """Ước lượng precision_macro / recall_macro khi JSON không có trường macro (GCN, RFEMLP)."""
    if not per_class:
        return None, None
    rows = list(per_class.values())
    try:
        p = sum(float(r["precision"]) for r in rows) / len(rows)
        r_ = sum(float(r["recall"]) for r in rows) / len(rows)
        return round(p, 4), round(r_, 4)
    except (KeyError, TypeError, ZeroDivisionError):
        return None, None


def _per_class_dict(data: dict[str, Any]) -> dict[str, dict] | None:
    test = data.get("test")
    if isinstance(test, dict) and isinstance(test.get("per_class"), dict):
        return test["per_class"]
    pc = data.get("per_class")
    return pc if isinstance(pc, dict) else None


def _test_sample_counts(data: dict[str, Any]) -> dict[str, int | None]:
    """Số mẫu test / đúng / sai từ confusion_matrix (hoặc support + accuracy)."""
    out: dict[str, int | None] = {"n_test": None, "n_correct": None, "n_wrong": None}
    cm = extract_confusion_matrix(data)
    if cm is not None:
        arr = np.asarray(cm, dtype=np.int64)
        n_test = int(arr.sum())
        n_correct = int(np.trace(arr))
        out["n_test"] = n_test
        out["n_correct"] = n_correct
        out["n_wrong"] = n_test - n_correct
        return out

    pc = _per_class_dict(data)
    if not pc:
        return out
    try:
        n_test = int(sum(int(v.get("support", 0)) for v in pc.values()))
    except (TypeError, ValueError):
        return out
    if n_test <= 0:
        return out
    out["n_test"] = n_test

    acc = data.get("test_accuracy")
    if acc is None and isinstance(data.get("test"), dict):
        acc = data["test"].get("accuracy")
    if acc is not None:
        n_correct = int(round(float(acc) * n_test))
        out["n_correct"] = n_correct
        out["n_wrong"] = n_test - n_correct
    return out


def load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def extract_row(name: str, data: dict[str, Any] | None, source: str) -> dict[str, Any]:
    """Chuẩn hóa một dòng so sánh."""
    row: dict[str, Any] = {
        "model": name,
        "n_test": None,
        "n_correct": None,
        "n_wrong": None,
        "accuracy": None,
        "precision_macro": None,
        "recall_macro": None,
        "f1_macro": None,
        "best_val_f1_macro": None,
        "metrics_source": source,
        "note": "",
    }
    if data is None:
        row["note"] = "missing file"
        return row

    test_block = data.get("test") if isinstance(data.get("test"), dict) else None
    if test_block and "f1_macro" in test_block:
        row["accuracy"] = test_block.get("accuracy")
        row["precision_macro"] = test_block.get("precision_macro")
        row["recall_macro"] = test_block.get("recall_macro")
        row["f1_macro"] = test_block.get("f1_macro")
        row["best_val_f1_macro"] = data.get("best_val_f1_macro")
    else:
        row["accuracy"] = data.get("test_accuracy")
        row["precision_macro"] = data.get("test_precision_macro")
        row["recall_macro"] = data.get("test_recall_macro")
        row["f1_macro"] = data.get("test_f1_macro")
        row["best_val_f1_macro"] = data.get("best_val_f1_macro")

    row.update(_test_sample_counts(data))

    pc = _per_class_dict(data)
    if isinstance(pc, dict):
        pm, rm = _mean_macro_from_per_class(pc)
        approx = []
        if row["precision_macro"] is None and pm is not None:
            row["precision_macro"] = pm
            approx.append("precision_macro ≈ mean(per_class)")
        if row["recall_macro"] is None and rm is not None:
            row["recall_macro"] = rm
            approx.append("recall_macro ≈ mean(per_class)")
        if approx:
            row["note"] = "; ".join(approx)

    return row


def fmt(x: float | None) -> str:
    if x is None:
        return "-"
    return f"{float(x):.4f}"


def fmt_int(x: int | None) -> str:
    if x is None:
        return "-"
    return str(int(x))


def fmt_pct_correct(n_correct: int | None, n_test: int | None) -> str:
    if n_correct is None or n_test is None or n_test <= 0:
        return "-"
    return f"{100.0 * n_correct / n_test:.2f}%"


def fmt_pct(n: int, total: int) -> str:
    if total <= 0:
        return "-"
    return f"{100.0 * n / total:.2f}%"


def _per_class_breakdown(
    data: dict[str, Any], class_labels: list[str]
) -> list[dict[str, Any]] | None:
    """Đúng/sai theo nhãn chuẩn (hàng CM), giống báo cáo mục 6.1."""
    cm = extract_confusion_matrix(data)
    if cm is not None:
        arr = np.asarray(cm, dtype=np.int64)
        if arr.shape[0] != len(class_labels):
            return None
        rows = []
        for i, label in enumerate(class_labels):
            n = int(arr[i].sum())
            correct = int(arr[i, i])
            rows.append({"label": label, "n": n, "correct": correct, "wrong": n - correct})
        return rows

    pc = _per_class_dict(data)
    if not pc:
        return None
    rows = []
    for label in class_labels:
        if label not in pc:
            continue
        st = pc[label]
        n = int(st.get("support", 0))
        recall = float(st.get("recall", 0))
        correct = int(round(recall * n))
        rows.append({"label": label, "n": n, "correct": correct, "wrong": n - correct})
    return rows or None


def write_test_breakdown_md(
    model_name: str,
    data: dict[str, Any] | None,
    class_labels: list[str],
    out_path: Path,
) -> bool:
    """Ghi báo cáo kiểu mục 6.1 (tổng + từng lớp)."""
    if data is None:
        return False
    breakdown = _per_class_breakdown(data, class_labels)
    counts = _test_sample_counts(data)
    n_test = counts.get("n_test")
    n_correct = counts.get("n_correct")
    n_wrong = counts.get("n_wrong")
    if breakdown is None or n_test is None:
        return False

    acc = data.get("test_accuracy")
    if acc is None and isinstance(data.get("test"), dict):
        acc = data["test"].get("accuracy")
    f1m = data.get("test_f1_macro")
    if f1m is None and isinstance(data.get("test"), dict):
        f1m = data["test"].get("f1_macro")

    lines = [
        f"# Phân tích test — {model_name}",
        "",
        f"Số lớp: **{len(class_labels)}**. Metric macro lấy từ `metrics.json`.",
        "",
        "## Độ đo tổng",
        "",
        "| Độ đo | Giá trị |",
        "|---|---:|",
        f"| Accuracy | {fmt(acc)} |",
        f"| F1 (macro) | {fmt(f1m)} |",
        "",
        "## Tổng hợp tập kiểm tra",
        "",
        "| | Số mẫu | Tỷ lệ |",
        "|---|---:|---:|",
        f"| Tổng mẫu | {n_test} | 100% |",
        f"| Dự đoán đúng | {n_correct} | {fmt_pct(n_correct or 0, n_test)} |",
        f"| Dự đoán sai | {n_wrong} | {fmt_pct(n_wrong or 0, n_test)} |",
        "",
        "## Theo từng lớp nhãn chuẩn",
        "",
        "Cột **Đúng** / **Sai**: số mẫu thuộc lớp đó được phân loại đúng hoặc sai.",
        "",
        "| Nhãn chuẩn | Số mẫu | Đúng | Sai |",
        "|---|---:|---:|---:|",
    ]
    for r in breakdown:
        lines.append(
            f"| {r['label']} | {r['n']} | {r['correct']} | {r['wrong']} |"
        )
    lines.append("")
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return True


def _slug(name: str) -> str:
    return (
        name.lower()
        .replace("(", "")
        .replace(")", "")
        .replace("→", "")
        .replace("+", "")
        .replace(" ", "_")
        .replace("__", "_")
        .strip("_")[:48]
    )


def _resolve_metrics_path(runs: Path, *candidates: str) -> Path:
    """Trả về path metrics.json đầu tiên tồn tại."""
    for rel in candidates:
        p = runs / rel / "metrics.json"
        if p.is_file():
            return p
    return runs / candidates[0] / "metrics.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Bảng so sánh model multi-class")
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=None,
        help="Gốc repo (chứa runs/, reports/). Mặc định: cha của thư mục scripts/",
    )
    parser.add_argument(
        "--fusion-dir",
        type=str,
        default="fusion",
        help="Tên thư mục run Fusion (vd fusion, fusion_no_smote, fusion_qcnn).",
    )
    parser.add_argument(
        "--include-gcn",
        action="store_true",
        help="Thêm dòng GCN-only (trước RFEMLP) — mặc định chỉ 3 nhánh chính.",
    )
    parser.add_argument(
        "--gcn-run",
        type=str,
        default="gcn_joern",
        help="Thư mục GCN khi --include-gcn (ưu tiên gcn_joern, fallback gcn).",
    )
    args = parser.parse_args()

    repo = args.repo_root
    if repo is None:
        repo = Path(__file__).resolve().parent.parent
    repo = repo.resolve()
    reports_dir = repo / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    runs = repo / "runs"
    fusion_name = args.fusion_dir.strip().strip("/\\")
    fusion_metrics = _resolve_metrics_path(runs, fusion_name)
    paths: dict[str, Path] = {
        "CodeBERT (nhánh chuỗi)": runs / "codebert" / "metrics.json",
        "GCN-RFEMLP (nhánh đồ thị)": runs / "gcn_rfemlp" / "metrics.json",
        "Fusion (CodeBERT + graph + MLP)": fusion_metrics,
    }
    if args.include_gcn:
        gcn_primary = args.gcn_run.strip().strip("/\\")
        paths = {
            "CodeBERT (nhánh chuỗi)": runs / "codebert" / "metrics.json",
            "GCN-only": _resolve_metrics_path(runs, gcn_primary, "gcn"),
            "GCN-RFEMLP (nhánh đồ thị)": runs / "gcn_rfemlp" / "metrics.json",
            "Fusion (CodeBERT + graph + MLP)": fusion_metrics,
        }

    cfg = resolve_class_config(metadata_dir=repo / "metadata")
    class_labels = cfg.class_names()

    rows_out: list[dict[str, Any]] = []
    raw_by_name: dict[str, dict[str, Any] | None] = {}
    for name, p in paths.items():
        raw = load_json(p)
        raw_by_name[name] = raw
        try:
            src_disp = str(p.relative_to(repo))
        except ValueError:
            src_disp = str(p)
        rows_out.append(extract_row(name, raw, src_disp))

    csv_path = reports_dir / "compare_models.csv"
    fields = [
        "model",
        "n_test",
        "n_correct",
        "n_wrong",
        "accuracy",
        "precision_macro",
        "recall_macro",
        "f1_macro",
        "best_val_f1_macro",
        "metrics_source",
        "note",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows_out:
            w.writerow(r)

    # Markdown
    md_lines = [
        "# So sánh mô hình — phát hiện lỗ hổng Java (multi-class)",
        "",
        "Ba nhánh chính (luận văn): **CodeBERT** | **GCN-RFEMLP** (MLP trên đặc trưng đồ thị) | **Fusion** (ghép vector + MLP đa lớp).",
        "",
        "Metric **test**: accuracy và **macro** P/R/F1 (phù hợp dữ liệu lệch class).",
        "`runs/final_model/` là gói inference — số liệu test Fusion lấy từ `runs/fusion/metrics.json` (hoặc thư mục `--fusion-dir`).",
        "",
        "| Mô hình | Test (mẫu) | Đúng | Sai | % đúng | Accuracy | F1 (macro) | Val F1 best |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows_out:
        bv = r.get("best_val_f1_macro")
        md_lines.append(
            f"| {r['model']} | {fmt_int(r.get('n_test'))} | {fmt_int(r.get('n_correct'))} | "
            f"{fmt_int(r.get('n_wrong'))} | {fmt_pct_correct(r.get('n_correct'), r.get('n_test'))} | "
            f"{fmt(r.get('accuracy'))} | {fmt(r.get('f1_macro'))} | "
            f"{fmt(bv) if bv is not None else '-'} |"
        )

    md_lines += [
        "",
        "### Metric đầy đủ (macro P/R/F1)",
        "",
        "| Mô hình | Precision (macro) | Recall (macro) | F1 (macro) |",
        "|---|---:|---:|---:|",
    ]
    for r in rows_out:
        md_lines.append(
            f"| {r['model']} | {fmt(r.get('precision_macro'))} | {fmt(r.get('recall_macro'))} | "
            f"{fmt(r.get('f1_macro'))} |"
        )

    md_lines += [
        "",
        "## Nguồn file",
        "",
    ]
    for r in rows_out:
        md_lines.append(f"- **{r['model']}**: `{r['metrics_source']}`")
        if r.get("note"):
            md_lines.append(f"  - {r['note'].strip()}")

    # Best by test F1 macro among available
    scored = [(r["model"], r.get("f1_macro")) for r in rows_out if r.get("f1_macro") is not None]
    if scored:
        best_name, best_f1 = max(scored, key=lambda x: x[1] or 0)
        md_lines += [
            "",
            "## Gợi ý đọc kết quả",
            "",
            f"- **F1 (macro) test cao nhất** trong bảng: **{best_name}** ({best_f1:.4f}).",
            "- Chi tiết từng class: xem `per_class` trong từng `metrics.json`.",
            "- Ma trận nhầm lẫn gộp: `python scripts/plot_confusion_matrices.py` → "
            "`reports/confusion_matrices_combined_*.png`.",
            "- Từng nhánh: `runs/<nhánh>/confusion_matrix.png` và `confusion_matrix_normalized.png`.",
            "",
        ]

    md_path = reports_dir / "compare_models.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    for name, raw in raw_by_name.items():
        slug = _slug(name)
        bp = reports_dir / f"test_breakdown_{slug}.md"
        write_test_breakdown_md(name, raw, class_labels, bp)

    breakdown_note = reports_dir / "test_breakdown_index.md"
    idx_lines = [
        "# Phân tích đúng/sai theo lớp (kiểu báo cáo mục 6.1)",
        "",
        f"Preset nhãn: `{cfg.source}` — **{cfg.num_classes}** lớp.",
        "",
    ]
    for name in raw_by_name:
        slug = _slug(name)
        p = reports_dir / f"test_breakdown_{slug}.md"
        if p.is_file():
            idx_lines.append(f"- [{name}](test_breakdown_{slug}.md)")
    breakdown_note.write_text("\n".join(idx_lines) + "\n", encoding="utf-8")

    def _out(msg: str) -> None:
        try:
            print(msg)
        except UnicodeEncodeError:
            print(msg.encode("ascii", errors="replace").decode("ascii"))

    _out(f"Saved: {csv_path}")
    _out(f"Saved: {md_path}")
    _out(f"Saved: {breakdown_note}")
    for name in raw_by_name:
        slug = _slug(name)
        bp = reports_dir / f"test_breakdown_{slug}.md"
        if bp.is_file():
            _out(f"Saved: {bp}")
    for r in rows_out:
        _out(
            f"  {r['model']:<36}  test={fmt_int(r.get('n_test'))}  "
            f"dung={fmt_int(r.get('n_correct'))}  sai={fmt_int(r.get('n_wrong'))}  "
            f"acc={fmt(r.get('accuracy'))}  F1={fmt(r.get('f1_macro'))}"
        )


if __name__ == "__main__":
    main()
