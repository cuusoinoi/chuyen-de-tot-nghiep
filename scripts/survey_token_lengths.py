"""
Khảo sát độ dài chuỗi token (CodeBERT / RoBERTa) trên tập nhãn — chọn max_length.

Tokenize giống train: GLMF (mặc định) hoặc raw → RobertaTokenizer → đếm input_ids
(kèm token đặc biệt <s>/</s>).

In tỷ lệ mẫu có length <= ngưỡng (128, 256, 384, 512) và gợi ý L đạt 50/60/70%.

Usage (từ thư mục gốc repo bản 2):
  python scripts/survey_token_lengths.py
  python scripts/survey_token_lengths.py --split train
  python scripts/survey_token_lengths.py --tokenization raw
  python scripts/survey_token_lengths.py --labels_csv metadata/labels_pipeline.csv

Output:
  reports/token_length_survey.md
  reports/token_length_survey.csv
  metadata/codebert_max_length.json  (max_length_chosen — sửa tay nếu cần; Bước 11 đọc file này)
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[1]
_SRC = _REPO / "src"
_CODEBERT = _REPO / "src" / "codebert"
for p in (_SRC, _CODEBERT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from codebert_max_length import FALLBACK_UNCONFIGURED  # noqa: E402
from label_rows import default_labels_csv  # noqa: E402
import glmf_tokenize  # noqa: E402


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
        return p.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return None


def load_tokenizer(model_name: str):
    from transformers import RobertaTokenizer

    return RobertaTokenizer.from_pretrained(model_name)


def token_length(tokenizer, text: str, tokenization: str) -> int:
    prepared = glmf_tokenize.code_for_subword_tokenizer(text, tokenization)
    ids = tokenizer.encode(prepared, add_special_tokens=True, truncation=False)
    return len(ids)


def suggest_length(lengths: np.ndarray, target_pct: float, candidates: list[int], model_max: int) -> int:
    """Smallest candidate L with pct(length <= L) >= target_pct, capped by model_max."""
    for L in sorted(candidates):
        if L > model_max:
            continue
        if float(np.mean(lengths <= L) * 100.0) >= target_pct:
            return L
    valid = [c for c in candidates if c <= model_max]
    return valid[-1] if valid else model_max


def main() -> None:
    meta = _REPO / "metadata"
    reports = _REPO / "reports"
    reports.mkdir(parents=True, exist_ok=True)

    argp = argparse.ArgumentParser(description="Survey token lengths for max_length choice")
    argp.add_argument(
        "--labels_csv",
        default=None,
        help="Mặc định: metadata/labels_pipeline.csv hoặc labels_all_with_split.csv",
    )
    argp.add_argument(
        "--split",
        default="train",
        choices=("train", "val", "test", "all"),
        help="Chỉ đếm mẫu thuộc split (mặc định train — giống tiêu chí chọn L cho huấn luyện).",
    )
    argp.add_argument(
        "--tokenization",
        default="glmf",
        choices=("glmf", "raw"),
        help="Khớp train_codebert.py (mặc định glmf).",
    )
    argp.add_argument(
        "--model_name",
        default="microsoft/codebert-base",
        help="Tokenizer Hugging Face (max_position_embeddings thường 512).",
    )
    argp.add_argument(
        "--thresholds",
        default="128,256,384,512",
        help="Các ngưỡng L in bảng (phân cách dấu phẩy).",
    )
    argp.add_argument(
        "--target_pcts",
        default="50,60,70",
        help="Tỷ lệ mẫu không bị cắt mục tiêu (%%) để gợi ý L.",
    )
    argp.add_argument("--max_samples", type=int, default=0, help="0 = toàn bộ; >0 giới hạn (debug).")
    args = argp.parse_args()

    labels_csv = Path(args.labels_csv) if args.labels_csv else default_labels_csv(meta)
    if not labels_csv.exists():
        print(f"ERROR: Không thấy {labels_csv}")
        print("Chạy pipeline nhãn (build labels → split → balance) trước, hoặc --labels_csv ...")
        sys.exit(1)

    thresholds = [int(x.strip()) for x in args.thresholds.split(",") if x.strip()]
    target_pcts = [float(x.strip()) for x in args.target_pcts.split(",") if x.strip()]

    print(f"Labels: {labels_csv}")
    print(f"Split: {args.split} | Tokenization: {args.tokenization} | Model: {args.model_name}")
    print("Loading tokenizer...")
    tokenizer = load_tokenizer(args.model_name)
    model_max = int(getattr(tokenizer, "model_max_length", 512))
    if model_max > 100_000:
        model_max = 512

    rows: list[dict] = []
    with open(labels_csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if args.split != "all" and r.get("split") != args.split:
                continue
            rows.append(r)

    if not rows:
        print(f"ERROR: Không có dòng nào cho split={args.split!r}")
        sys.exit(1)

    lengths: list[int] = []
    char_lens: list[int] = []
    missing = 0
    n_proc = 0

    for i, r in enumerate(rows):
        if args.max_samples and n_proc >= args.max_samples:
            break
        code = read_code_text(r)
        if not code:
            missing += 1
            continue
        try:
            L = token_length(tokenizer, code, args.tokenization)
        except Exception as e:
            print(f"WARN skip {r.get('sample_id')}: {e}")
            missing += 1
            continue
        lengths.append(L)
        char_lens.append(len(code))
        n_proc += 1
        if (i + 1) % 2000 == 0:
            print(f"  ... {n_proc} mẫu tokenized")

    if not lengths:
        print("ERROR: Không tokenize được mẫu nào (thiếu file snippet?).")
        sys.exit(1)

    arr = np.array(lengths, dtype=np.int64)
    chars = np.array(char_lens, dtype=np.int64)

    pct_at = {}
    for t in thresholds:
        pct_at[t] = float(np.mean(arr <= t) * 100.0)

    suggestions = {}
    for tp in target_pcts:
        suggestions[tp] = suggest_length(arr, tp, thresholds, model_max)

    # CSV per-sample optional summary — only aggregate rows in csv
    csv_path = reports / "token_length_survey.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerow(["labels_csv", str(labels_csv)])
        w.writerow(["split", args.split])
        w.writerow(["tokenization", args.tokenization])
        w.writerow(["model_name", args.model_name])
        w.writerow(["model_max_positions", model_max])
        w.writerow(["samples_total_rows", len(rows)])
        w.writerow(["samples_tokenized", len(arr)])
        w.writerow(["samples_missing_code", missing])
        w.writerow(["length_min", int(arr.min())])
        w.writerow(["length_max", int(arr.max())])
        w.writerow(["length_mean", round(float(arr.mean()), 2)])
        w.writerow(["length_median", int(np.median(arr))])
        w.writerow(["length_p90", int(np.percentile(arr, 90))])
        w.writerow(["length_p95", int(np.percentile(arr, 95))])
        w.writerow(["char_len_median", int(np.median(chars))])
        for t in thresholds:
            w.writerow([f"pct_at_most_{t}_tokens", round(pct_at[t], 2)])
        for tp, L in suggestions.items():
            w.writerow([f"suggest_L_for_{int(tp)}pct", L])

    md_lines = [
        "# Khảo sát độ dài token (CodeBERT)",
        "",
        f"- **Nguồn nhãn:** `{labels_csv}`",
        f"- **Split:** `{args.split}`",
        f"- **Tokenization:** `{args.tokenization}` (khớp `train_codebert.py`)",
        f"- **Tokenizer:** `{args.model_name}` (giới hạn vị trí ≈ **{model_max}**)",
        f"- **Mẫu tokenize được:** {len(arr)} / {len(rows)} (thiếu mã: {missing})",
        "",
        "## Thống kê độ dài token (có special tokens)",
        "",
        "| Chỉ số | Giá trị |",
        "|--------|--------:|",
        f"| Min | {int(arr.min())} |",
        f"| Median | {int(np.median(arr))} |",
        f"| Mean | {float(arr.mean()):.1f} |",
        f"| P90 | {int(np.percentile(arr, 90))} |",
        f"| P95 | {int(np.percentile(arr, 95))} |",
        f"| Max | {int(arr.max())} |",
        f"| Median độ dài ký tự (mã gốc) | {int(np.median(chars))} |",
        "",
        "## Tỷ lệ mẫu có độ dài ≤ L (không bị truncate nếu đặt max_length = L)",
        "",
        "| max_length (L) | % mẫu vừa khung |",
        "|----------------:|----------------:|",
    ]
    for t in sorted(thresholds):
        md_lines.append(f"| {t} | {pct_at[t]:.1f}% |")

    md_lines.extend([
        "",
        "## Gợi ý L theo tiêu chí “phần lớn mẫu không bị cắt”",
        "",
        "| Mục tiêu % mẫu ≤ L | L nhỏ nhất trong các ngưỡng thử |",
        "|---------------------:|----------------------------------:|",
    ])
    for tp, L in sorted(suggestions.items()):
        md_lines.append(f"| {int(tp)}% | **{L}** |")

    current = FALLBACK_UNCONFIGURED
    cur_pct = pct_at.get(current, float(np.mean(arr <= current) * 100.0))
    md_lines.extend([
        "",
        "## So với pipeline hiện tại",
        "",
        f"- **`max_length` fallback script (nếu bỏ flag):** **{FALLBACK_UNCONFIGURED}** → "
        f"{cur_pct:.1f}% mẫu split `{args.split}` **không** bị cắt.",
        f"- **768** là chiều **vector đặc trưng** (hidden size), **không** dùng làm max_length token.",
        "",
        "### Khuyến nghị",
        "",
    ])

    rec = suggestions.get(60.0) or suggestions.get(50.0) or 256
    if cur_pct >= 60.0:
        md_lines.append(
            f"- Giữ **`max_length_chosen={FALLBACK_UNCONFIGURED}`**: đã phủ ≥ ~60% mẫu ({cur_pct:.1f}%)."
        )
    elif pct_at.get(384, 0) >= 60.0:
        md_lines.append(
            f"- Cân nhắc **`--max_length 384`**: ~{pct_at[384]:.1f}% mẫu vừa khung (train chậm hơn, giảm batch nếu OOM)."
        )
    elif pct_at.get(512, 0) >= 50.0:
        md_lines.append(
            f"- Cân nhắc **`--max_length 512`** (trần model): ~{pct_at[512]:.1f}% mẫu vừa khung."
        )
    else:
        md_lines.append(
            f"- Nhiều mẫu rất dài (max token {int(arr.max())}). Thử **512** + ghi nhận truncate; "
            "hoặc cắt snippet theo method khi build labels."
        )
    md_lines.append(f"- Gợi ý từ khảo sát (≈60%): **`--max_length {rec}`**.")
    md_lines.append("")
    md_lines.append(
        f"- **File chốt L (dùng cho Bước 11):** `metadata/codebert_max_length.json` "
        f"(trường `max_length_chosen` = {rec}; sửa file nếu không đồng ý gợi ý)."
    )
    md_lines.append("")
    md_lines.append(f"Chi tiết số: `{csv_path}`")

    md_path = reports / "token_length_survey.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    chosen_path = meta / "codebert_max_length.json"
    chosen_cfg = {
        "max_length_chosen": int(rec),
        "max_length_recommended": int(rec),
        "script_default_if_omit_flag": FALLBACK_UNCONFIGURED,
        "model_max_positions": model_max,
        "split_surveyed": args.split,
        "tokenization": args.tokenization,
        "pct_no_truncate_at_chosen": round(pct_at.get(int(rec), 0.0), 2),
        f"pct_no_truncate_at_{FALLBACK_UNCONFIGURED}": round(
            pct_at.get(FALLBACK_UNCONFIGURED, 0.0), 2
        ),
        "pct_no_truncate_at_512": round(pct_at.get(512, 0.0), 2),
        "note": (
            "Sửa max_length_chosen trước Bước 11. Train/extract: đọc file này (xem HUONG_DAN.md). "
            f"Không bỏ --max_length và trông chờ {FALLBACK_UNCONFIGURED} nếu đã chọn giá trị khác."
        ),
    }
    with open(chosen_path, "w", encoding="utf-8") as f:
        json.dump(chosen_cfg, f, indent=2, ensure_ascii=False)

    print("\n--- Results ---")
    print(f"Mẫu: {len(arr)} | median token: {int(np.median(arr))} | max: {int(arr.max())}")
    for t in sorted(thresholds):
        print(f"  <= {t} tokens: {pct_at[t]:.1f}%")
    for tp, L in sorted(suggestions.items()):
        print(f"  Gợi ý L cho {int(tp)}%: {L}")
    print(f"\nĐã ghi: {md_path}")
    print(f"        {csv_path}")
    print(f"        {chosen_path}  (max_length_chosen={rec})")


if __name__ == "__main__":
    main()
