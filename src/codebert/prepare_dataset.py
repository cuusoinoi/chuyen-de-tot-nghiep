"""
Step 9.1: Prepare CodeBERT JSONL files từ nhãn đã split (mặc định `metadata/labels_pipeline.csv`).

`labels_pipeline.csv` do `scripts/balance_and_report.py` tạo: train + val + test (thứ tự cố định;
mặc định **không** lặp dòng CSV — cân fusion bằng SMOTE ở bước 11.1).
Nếu chưa chạy bước balance, fallback `labels_all_with_split.csv`.

`text` = mã nguồn **thô** từ CSV. Tokenization (GLMF / raw) do `train_codebert.py` và `extract_features.py`
theo `tokenization_config.json` sau khi train — giữ một nguồn mã, tránh lệch train/infer.

Usage:
  python src/codebert/prepare_dataset.py
  python src/codebert/prepare_dataset.py --no_train_balanced   # chỉ dùng labels_all_with_split.csv
"""

import csv
import json
import argparse
import sys
from pathlib import Path

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from label_rows import default_labels_csv, load_pipeline_meta  # noqa: E402


def read_code_text(row: dict) -> str | None:
    if row["unit"] == "method" and row["snippet_path"]:
        p = Path(row["snippet_path"])
    elif row["file_path"]:
        p = Path(row["file_path"])
    else:
        return None
    if not p.exists():
        return None
    try:
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except Exception:
        return None


def main():
    _META = Path(__file__).resolve().parents[2] / "metadata"
    argp = argparse.ArgumentParser(description="Prepare CodeBERT JSONL")
    argp.add_argument(
        "--labels_csv",
        default=None,
        help="Mặc định: labels_pipeline.csv (sau balance) hoặc labels_all_with_split.csv",
    )
    argp.add_argument(
        "--no_train_balanced",
        action="store_true",
        help="Luôn đọc metadata/labels_all_with_split.csv (bỏ qua labels_pipeline.csv).",
    )
    argp.add_argument("--out_dir",
                      default=r"D:\Chuyen de tot nghiep\data\processed\codebert")
    args = argp.parse_args()

    if args.labels_csv:
        labels_csv = Path(args.labels_csv)
    elif args.no_train_balanced:
        labels_csv = _META / "labels_all_with_split.csv"
    else:
        labels_csv = default_labels_csv(_META)
        if labels_csv.name == "labels_all_with_split.csv":
            print(
                "NOTE: Chưa có labels_pipeline.csv — dùng train gốc. "
                "Chạy scripts/balance_and_report.py sau split để tạo labels_pipeline + class_weights."
            )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(labels_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    counts = {"train": 0, "val": 0, "test": 0}
    skipped = 0

    writers = {}
    for split in ["train", "val", "test"]:
        writers[split] = open(out_dir / f"{split}.jsonl", "w", encoding="utf-8")

    for r in rows:
        text = read_code_text(r)
        if text is None or len(text) == 0:
            skipped += 1
            continue

        split = r["split"]
        record = {
            "sample_id": r["sample_id"],
            "text": text,
            "label": int(r["label_id"]),
            "vuln_class": r["vuln_class"],
        }
        writers[split].write(json.dumps(record, ensure_ascii=False) + "\n")
        counts[split] += 1

    for w in writers.values():
        w.close()

    pm = load_pipeline_meta(_META) if labels_csv.name == "labels_pipeline.csv" else None
    meta = {
        "labels_csv": str(labels_csv),
        "note": "JSONL chứa text thô. GLMF/RoBERTa: dùng --tokenization trong train_codebert (mặc định glmf).",
        "train_oversampled_csv": bool(pm.get("train_oversampled_csv")) if pm else False,
        "reference": "Hussain et al. — GLMF; CodeBERT HF vẫn BPE sau bước tiền xử lý.",
    }
    (out_dir / "codebert_prep_meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"Skipped (missing/empty code): {skipped}")
    print(f"Meta: {out_dir / 'codebert_prep_meta.json'}")
    for split in ["train", "val", "test"]:
        path = out_dir / f"{split}.jsonl"
        print(f"  {split}: {counts[split]:>6d} samples -> {path}")


if __name__ == "__main__":
    main()
