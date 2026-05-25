"""
Step 7: Class imbalance handling + data statistics report.

Mặc định (khuyến nghị đồ án + Joern):
  1. Class weights (inverse frequency) từ train gốc → loss CodeBERT / GCN / RFEMLP / Fusion
  2. labels_pipeline.csv = train + val + test (KHÔNG lặp mẫu CSV) — giảm ~8× công Joern
  3. SMOTE trên vector fusion train: build_fusion_dataset.py --smote (bước 11.1)

Tùy chọn legacy: --oversample → labels_train_balanced.csv + train lặp đến class lớn nhất.

Input:  metadata/labels_all_with_split.csv
Output: metadata/class_weights.json, label_map.json, num_classes.json,
        metadata/labels_pipeline.csv, metadata/pipeline_meta.json,
        reports/data_stats.md, reports/class_distribution.png
        (+ labels_train_balanced.csv nếu --oversample)

Usage:
  python scripts/balance_and_report.py
  python scripts/balance_and_report.py --oversample
"""

import csv
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Balance + report")
    parser.add_argument("--meta_dir", type=Path, default=repo / "metadata")
    parser.add_argument("--report_dir", type=Path, default=repo / "reports")
    parser.add_argument(
        "--oversample",
        action="store_true",
        help="Lặp mẫu train CSV đến bằng class lớn nhất (legacy ~120k train; không khuyến nghị khi dùng Joern).",
    )
    args = parser.parse_args()

    meta = Path(args.meta_dir)
    report = Path(args.report_dir)
    report.mkdir(parents=True, exist_ok=True)

    with open(meta / "labels_all_with_split.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    label_ids_numeric = [
        int(r["label_id"]) for r in rows if str(r.get("label_id", "")).strip().isdigit()
    ]
    NUM_CLASSES = max(label_ids_numeric) + 1 if label_ids_numeric else 0
    ID_TO_CLASS: dict[int, str] = {}
    for r in rows:
        if not str(r.get("label_id", "")).strip().isdigit():
            continue
        lid = int(r["label_id"])
        if lid not in ID_TO_CLASS:
            ID_TO_CLASS[lid] = r.get("vuln_class", f"class_{lid}")
    for cid in range(NUM_CLASSES):
        ID_TO_CLASS.setdefault(cid, f"label_{cid}")

    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]
    test_rows = [r for r in rows if r["split"] == "test"]

    # ── 1) Class weights (from training set only) ──
    train_counter = Counter(int(r["label_id"]) for r in train_rows)
    total_train = len(train_rows)

    class_weights = {}
    for cid in range(NUM_CLASSES):
        count = train_counter.get(cid, 1)
        class_weights[cid] = round(total_train / (NUM_CLASSES * count), 4)

    with open(meta / "class_weights.json", "w", encoding="utf-8") as f:
        json.dump(class_weights, f, indent=2)
    print(f"Saved: {meta / 'class_weights.json'}")

    # ── 2) Label map ──
    label_map = {str(k): v for k, v in ID_TO_CLASS.items()}
    with open(meta / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2, ensure_ascii=False)
    print(f"Saved: {meta / 'label_map.json'}")

    nc_path = meta / "num_classes.json"
    with open(nc_path, "w", encoding="utf-8") as f:
        json.dump({"num_classes": NUM_CLASSES}, f, indent=2)
    print(f"Saved: {nc_path} (cập nhật src/train_* cho khớp số lớp này)")

    fieldnames = list(rows[0].keys())

    # ── 3) Pipeline CSV (thứ tự cố định: train → val → test) ──
    train_by_class = defaultdict(list)
    for r in train_rows:
        train_by_class[int(r["label_id"])].append(r)

    balanced_rows: list[dict] = []
    if args.oversample:
        max_count = max(train_counter.values()) if train_counter else 0
        for cid in range(NUM_CLASSES):
            class_rows = train_by_class[cid]
            if not class_rows:
                continue
            count = len(class_rows)
            repeats = max_count // count
            remainder = max_count % count
            balanced_rows.extend(class_rows * repeats)
            balanced_rows.extend(class_rows[:remainder])
        with open(meta / "labels_train_balanced.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            for r in balanced_rows:
                w.writerow(r)
        print(f"Saved: {meta / 'labels_train_balanced.csv'} ({len(balanced_rows)} rows, legacy oversample)")
        pipeline_train = balanced_rows
    else:
        pipeline_train = train_rows
        print(
            "Train CSV: không oversample (mặc định). "
            "Cân train fusion: dùng build_fusion_dataset.py --smote (bước 11.1)."
        )

    pipeline_rows = pipeline_train + val_rows + test_rows
    pipeline_path = meta / "labels_pipeline.csv"
    with open(pipeline_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in pipeline_rows:
            w.writerow(r)
    print(
        f"Saved: {pipeline_path} ({len(pipeline_rows)} rows — "
        f"train={'oversampled' if args.oversample else 'gốc'} + val + test)"
    )

    pipeline_meta = {
        "train_oversampled_csv": bool(args.oversample),
        "train_rows_original": len(train_rows),
        "train_rows_in_pipeline": len(pipeline_train),
        "smote_fusion_recommended": not args.oversample,
        "note": "SMOTE chỉ trên vector 896-d train trong build_fusion_dataset.py; không nhân CPG/Joern.",
    }
    with open(meta / "pipeline_meta.json", "w", encoding="utf-8") as f:
        json.dump(pipeline_meta, f, indent=2, ensure_ascii=False)
    print(f"Saved: {meta / 'pipeline_meta.json'}")

    # ── 4) Statistics ──
    all_counter = Counter(r["vuln_class"] for r in rows)
    source_class = defaultdict(lambda: Counter())
    for r in rows:
        source_class[r["vuln_class"]][r["source"]] += 1

    split_class = defaultdict(lambda: Counter())
    for r in rows:
        split_class[r["split"]][r["vuln_class"]] += 1

    max_cls = max(all_counter.values())
    min_cls = min(all_counter.values())
    imbalance_ratio = round(max_cls / min_cls, 1)

    # ── 5) Write report ──
    lines = [
        "# Thống kê dữ liệu — Multi-class Vulnerability Detection",
        "",
        "*(HUONG_DAN: huấn luyện multi-class dùng **CrossEntropyLoss** + `class_weights`; "
        "Fusion: **Fusion QCNN** (PennyLane) theo Hussain et al., *Sci Rep* 2024.)*",
        "",
        f"**Tổng mẫu**: {len(rows)}  ",
        f"**Số class**: {NUM_CLASSES} (1 safe + {NUM_CLASSES-1} vulnerability types)  ",
        f"**Imbalance ratio**: {imbalance_ratio}:1 (class lớn nhất / class nhỏ nhất)",
        "",
        "## Phân bố theo class",
        "",
        "| ID | vuln_class | Tổng | Juliet | SARD |",
        "|---|---|---|---|---|",
    ]
    for cid in range(NUM_CLASSES):
        cls = ID_TO_CLASS[cid]
        total = all_counter.get(cls, 0)
        juliet = source_class[cls].get("juliet", 0)
        sard = source_class[cls].get("sard", 0)
        lines.append(f"| {cid} | {cls} | {total:,} | {juliet:,} | {sard:,} |")

    lines += [
        "",
        "## Phân bố theo split",
        "",
        "| vuln_class | Train | Val | Test |",
        "|---|---|---|---|",
    ]
    for cid in range(NUM_CLASSES):
        cls = ID_TO_CLASS[cid]
        tr = split_class["train"].get(cls, 0)
        va = split_class["val"].get(cls, 0)
        te = split_class["test"].get(cls, 0)
        lines.append(f"| {cls} | {tr:,} | {va:,} | {te:,} |")

    lines += [
        "",
        "## Class weights (cho CrossEntropyLoss)",
        "",
        "| ID | vuln_class | Train count | Weight |",
        "|---|---|---|---|",
    ]
    for cid in range(NUM_CLASSES):
        cls = ID_TO_CLASS[cid]
        cnt = train_counter.get(cid, 0)
        w = class_weights.get(cid, 0)
        lines.append(f"| {cid} | {cls} | {cnt:,} | {w:.4f} |")

    lines += [
        "",
        "## Cân bằng lớp (chiến lược mặc định)",
        "",
        f"- **Train gốc (CSV):** {len(train_rows):,} samples — **không** lặp dòng (tránh nhân ~8× công Joern).",
        f"- **Class weights:** `metadata/class_weights.json` — dùng trong `CrossEntropyLoss` (CodeBERT, GCN, RFEMLP, Fusion).",
        f"- **SMOTE fusion:** bước 11.1 — `build_fusion_dataset.py --smote` trên vector train 896-d (sau khi ghép CodeBERT + graph).",
    ]
    if args.oversample:
        max_count = max(train_counter.values()) if train_counter else 0
        lines += [
            "",
            "## Oversampling CSV (legacy `--oversample`)",
            "",
            f"- Sau oversampling train: {len(balanced_rows):,} samples",
            f"- Mỗi class lặp đến class lớn nhất ({max_count:,} samples)",
        ]
    lines += [
        "",
        "## Ghi chú",
        "",
        "- `metadata/labels_pipeline.csv`: train + val + test (thứ tự cố định) — dùng cho JSONL, PyG, features, fusion.",
        "- Không kết hợp SMOTE fusion + oversample CSV; ablation: chỉ weights / chỉ SMOTE / legacy oversample.",
    ]

    report_md = report / "data_stats.md"
    report_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {report_md}")

    # ── 6) Chart ──
    if HAS_MPL:
        class_names = [ID_TO_CLASS[i] for i in range(NUM_CLASSES)]
        counts = [all_counter.get(c, 0) for c in class_names]

        fig, ax = plt.subplots(figsize=(12, 6))
        bars = ax.barh(class_names, counts, color="#4C72B0")
        ax.set_xlabel("Number of samples")
        ax.set_title("Class Distribution (All Data)")
        ax.invert_yaxis()
        for bar, count in zip(bars, counts):
            ax.text(bar.get_width() + 50, bar.get_y() + bar.get_height()/2,
                    f"{count:,}", va="center", fontsize=9)
        plt.tight_layout()
        chart_path = report / "class_distribution.png"
        plt.savefig(chart_path, dpi=150)
        plt.close()
        print(f"Saved: {chart_path}")
    else:
        print("matplotlib not installed, skipping chart")

    # ── Summary ──
    print(f"\n{'='*50}")
    print("Class weights:")
    for cid in range(NUM_CLASSES):
        cls = ID_TO_CLASS[cid]
        print(f"  [{cid:>2}] {cls:<24s}: weight={class_weights[cid]:.4f}  (train={train_counter.get(cid,0)})")


if __name__ == "__main__":
    main()
