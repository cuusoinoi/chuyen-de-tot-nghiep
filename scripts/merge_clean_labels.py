"""
Step 5: Merge Juliet + SARD labels, deduplicate, clean.

Mặc định bật tiền xử lý theo tinh thần Hussain et al. (Sci Rep 2024):
  - Gỡ trùng chính xác (hash)
  - Gỡ gần trùng (clone): decision tree tạo bucket ứng viên + Jaccard token
  - Outlier trên log1p(độ dài) theo từng label_id + Z-score
  - Ghi log để reproducibility

Input:  metadata/juliet_labels.csv
        metadata/sard_labels.csv
Output: metadata/labels_all_clean.csv
        metadata/duplicates_removed.csv
        metadata/near_duplicates_removed.csv   (paper_style)
        metadata/outliers_removed.csv          (paper_style)
        metadata/paper_preprocess_log.json     (paper_style)

Usage:
  python scripts/merge_clean_labels.py
  python scripts/merge_clean_labels.py --legacy_merge
  python scripts/merge_clean_labels.py --near_dup_threshold 0.95 --outlier_z 3.0
"""

from __future__ import annotations

import csv
import hashlib
import json
import argparse
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
from sklearn.tree import DecisionTreeRegressor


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
        return p.read_text(encoding="utf-8", errors="ignore")
    except Exception:
        return None


def code_hash(text: str) -> str:
    normalized = " ".join(text.split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def token_jaccard(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union


def code_tabular_features(text: str) -> np.ndarray:
    """Đặc trưng bảng cho decision tree blocking (reproducible)."""
    n = len(text)
    lines = text.count("\n") + 1
    alnum = sum(1 for c in text if c.isalnum())
    alnum_ratio = alnum / n if n else 0.0
    semi = text.count(";")
    return np.array(
        [
            np.log1p(n),
            np.log1p(lines),
            semi,
            alnum_ratio,
        ],
        dtype=np.float64,
    )


def greedy_near_dup_within_group(
    group_rows: list[dict],
    texts: dict[str, str],
    jaccard_min: float,
) -> tuple[list[dict], list[dict]]:
    """Giữ một mẫu trong các cặp gần trùng (Jaccard token >= ngưỡng)."""
    if len(group_rows) <= 1:
        return group_rows, []

    sorted_rows = sorted(group_rows, key=lambda r: r["_code_hash"])
    kept: list[dict] = []
    removed: list[dict] = []
    kept_token_sets: list[set[str]] = []

    for r in sorted_rows:
        sid = r["sample_id"]
        t = texts.get(sid, "")
        st = set(t.split())
        is_dup = False
        for sk in kept_token_sets:
            if not st and not sk:
                jac = 1.0
            elif not st or not sk:
                jac = 0.0
            else:
                inter = len(st & sk)
                union = len(st | sk)
                jac = inter / union if union else 0.0
            if jac >= jaccard_min:
                is_dup = True
                break
        if is_dup:
            removed.append(r)
        else:
            kept.append(r)
            kept_token_sets.append(st)

    return kept, removed


def apply_decision_tree_blocking_near_dup(
    rows: list[dict],
    texts: dict[str, str],
    *,
    max_leaf_nodes: int,
    near_dup_threshold: float,
    random_state: int,
) -> tuple[list[dict], list[dict]]:
    """
    Decision tree học partition trên đặc trưng bảng (target = log1p(len)),
    sau đó gỡ gần trùng trong từng lá ∩ label_id.
    Cách làm này cố định seed và có thể mô tả trong luận văn như
    "tree-based candidate generation" tương ứng phần duplicate removal trong bài báo.
    """
    if not rows:
        return [], []

    X = np.stack([code_tabular_features(texts[r["sample_id"]]) for r in rows])
    y = np.array([np.log1p(len(texts[r["sample_id"]])) for r in rows], dtype=np.float64)

    tree = DecisionTreeRegressor(
        max_leaf_nodes=max_leaf_nodes,
        random_state=random_state,
    )
    tree.fit(X, y)
    leaves = tree.apply(X)

    by_bucket: dict[tuple[int, str], list[dict]] = defaultdict(list)
    for r, leaf in zip(rows, leaves):
        key = (int(leaf), r["label_id"])
        by_bucket[key].append(r)

    kept_all: list[dict] = []
    removed_all: list[dict] = []

    for _key, bucket in sorted(by_bucket.items(), key=lambda x: x[0]):
        k, rem = greedy_near_dup_within_group(bucket, texts, near_dup_threshold)
        kept_all.extend(k)
        removed_all.extend(rem)

    return kept_all, removed_all


def remove_length_outliers(
    rows: list[dict],
    texts: dict[str, str],
    *,
    outlier_z: float,
    min_chars: int,
) -> tuple[list[dict], list[dict]]:
    """Z-score trên log1p(độ dài) trong từng label_id; loại mẫu |z| > ngưỡng. Luôn loại quá ngắn."""
    use_z = outlier_z > 0

    by_label: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_label[r["label_id"]].append(r)

    kept: list[dict] = []
    removed: list[dict] = []

    for lid, group in by_label.items():
        lens_log = np.array(
            [np.log1p(len(texts[r["sample_id"]])) for r in group], dtype=np.float64
        )

        if not use_z or len(group) < 3:
            for r in group:
                nchars = len(texts[r["sample_id"]])
                if nchars < min_chars:
                    removed.append(r)
                else:
                    kept.append(r)
            continue

        mu = float(lens_log.mean())
        sig = float(lens_log.std()) + 1e-9

        for r, ll in zip(group, lens_log):
            nchars = len(texts[r["sample_id"]])
            z = abs((ll - mu) / sig)
            if nchars < min_chars or z > outlier_z:
                removed.append(r)
            else:
                kept.append(r)

    return kept, removed


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Merge + clean labels (paper-style optional)")
    parser.add_argument("--meta_dir", type=Path, default=repo / "metadata")
    parser.add_argument(
        "--legacy_merge",
        action="store_true",
        help="Chỉ gộp + dedup hash như pipeline cũ (tắt tree/near-dup/outlier).",
    )
    parser.add_argument("--tree_max_leaf_nodes", type=int, default=512)
    parser.add_argument("--near_dup_threshold", type=float, default=0.95)
    parser.add_argument("--outlier_z", type=float, default=3.0)
    parser.add_argument("--min_code_chars", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    paper_style = not args.legacy_merge

    meta = Path(args.meta_dir)
    juliet_csv = meta / "juliet_labels.csv"
    sard_csv = meta / "sard_labels.csv"

    all_rows = []
    for csv_path in [juliet_csv, sard_csv]:
        with open(csv_path, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                all_rows.append(r)

    print(f"Total rows before cleaning: {len(all_rows)}")
    print(f"  Juliet: {sum(1 for r in all_rows if r['source']=='juliet')}")
    print(f"  SARD:   {sum(1 for r in all_rows if r['source']=='sard')}")

    # 1) Remove rows with missing file/snippet + cache text
    valid = []
    missing_count = 0
    texts: dict[str, str] = {}

    for r in all_rows:
        text = read_code_text(r)
        if text is None or len(text.strip()) == 0:
            missing_count += 1
        else:
            r["_code_hash"] = code_hash(text)
            r["_code_len"] = str(len(text))
            texts[r["sample_id"]] = text
            valid.append(r)

    print(f"\nRemoved (missing file/empty): {missing_count}")

    # 2) Validate label_id (số nguyên >= 0; số lớp do upstream quyết định)
    label_ok = []
    bad_label = 0
    for r in valid:
        lid = str(r["label_id"]).strip()
        if lid.isdigit() and int(lid) >= 0:
            label_ok.append(r)
        else:
            bad_label += 1

    print(f"Removed (invalid label_id): {bad_label}")

    # 3) Exact deduplicate by code hash + label
    seen = {}
    deduped = []
    duplicates = []
    for r in label_ok:
        key = r["_code_hash"] + "_" + r["label_id"]
        if key in seen:
            duplicates.append(r)
        else:
            seen[key] = True
            deduped.append(r)

    print(f"Removed (exact duplicate code): {len(duplicates)}")

    near_removed: list[dict] = []
    out_removed: list[dict] = []

    if paper_style:
        print("\n--- Paper-style preprocessing (Sci Rep 2024 spirit) ---")
        deduped, near_removed = apply_decision_tree_blocking_near_dup(
            deduped,
            texts,
            max_leaf_nodes=args.tree_max_leaf_nodes,
            near_dup_threshold=args.near_dup_threshold,
            random_state=args.seed,
        )
        print(f"Removed (near-duplicate / clone, tree buckets): {len(near_removed)}")

        deduped, out_removed = remove_length_outliers(
            deduped,
            texts,
            outlier_z=args.outlier_z,
            min_chars=args.min_code_chars,
        )
        print(f"Removed (length outliers / too short): {len(out_removed)}")

        log_path = meta / "paper_preprocess_log.json"
        log_data = {
            "paper_style": True,
            "tree_max_leaf_nodes": args.tree_max_leaf_nodes,
            "near_dup_threshold": args.near_dup_threshold,
            "outlier_z": args.outlier_z,
            "min_code_chars": args.min_code_chars,
            "seed": args.seed,
            "counts": {
                "input_rows": len(all_rows),
                "missing_empty": missing_count,
                "invalid_label": bad_label,
                "exact_duplicate": len(duplicates),
                "near_duplicate": len(near_removed),
                "outlier_or_too_short": len(out_removed),
                "final": len(deduped),
            },
            "normalization_note": (
                "Z-score outlier rule applied per label_id on log1p(code length). "
                "Global Z-scaling of learned features is done at training time (e.g. RFEMLP scaler)."
            ),
        }
        log_path.write_text(json.dumps(log_data, indent=2), encoding="utf-8")
        print(f"Wrote: {log_path}")

    print(f"\nFinal clean samples: {len(deduped)}")

    class_counter = Counter()
    source_counter = Counter()
    for r in deduped:
        class_counter[r["vuln_class"]] += 1
        source_counter[r["source"]] += 1

    print("\n=== By source ===")
    for src, cnt in source_counter.most_common():
        print(f"  {src}: {cnt}")

    print("\n=== By vuln_class ===")
    for cls, cnt in class_counter.most_common():
        print(f"  {cls:<24s}: {cnt:>6d}")

    out_fieldnames = [
        "sample_id", "source", "file_path", "unit", "method_name",
        "snippet_path", "label_str", "label_id", "cwe_id",
        "vuln_class", "owasp_group", "group_id", "code_hash", "code_len",
    ]
    out_csv = meta / "labels_all_clean.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=out_fieldnames)
        w.writeheader()
        for r in deduped:
            w.writerow({
                "sample_id": r["sample_id"],
                "source": r["source"],
                "file_path": r["file_path"],
                "unit": r["unit"],
                "method_name": r["method_name"],
                "snippet_path": r["snippet_path"],
                "label_str": r["label_str"],
                "label_id": r["label_id"],
                "cwe_id": r["cwe_id"],
                "vuln_class": r["vuln_class"],
                "owasp_group": r["owasp_group"],
                "group_id": r["group_id"],
                "code_hash": r["_code_hash"],
                "code_len": r["_code_len"],
            })

    dup_csv = meta / "duplicates_removed.csv"
    with open(dup_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "sample_id", "source", "file_path", "vuln_class",
            "label_id", "code_hash",
        ])
        w.writeheader()
        for r in duplicates:
            w.writerow({
                "sample_id": r["sample_id"],
                "source": r["source"],
                "file_path": r["file_path"],
                "vuln_class": r["vuln_class"],
                "label_id": r["label_id"],
                "code_hash": r["_code_hash"],
            })

    if paper_style:
        near_csv = meta / "near_duplicates_removed.csv"
        with open(near_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "sample_id", "source", "file_path", "vuln_class", "label_id", "code_hash",
            ])
            w.writeheader()
            for r in near_removed:
                w.writerow({
                    "sample_id": r["sample_id"],
                    "source": r["source"],
                    "file_path": r["file_path"],
                    "vuln_class": r["vuln_class"],
                    "label_id": r["label_id"],
                    "code_hash": r["_code_hash"],
                })
        print(f"Near-dup log: {near_csv}")

        out_csv2 = meta / "outliers_removed.csv"
        with open(out_csv2, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=[
                "sample_id", "source", "file_path", "vuln_class", "label_id", "code_hash",
            ])
            w.writeheader()
            for r in out_removed:
                w.writerow({
                    "sample_id": r["sample_id"],
                    "source": r["source"],
                    "file_path": r["file_path"],
                    "vuln_class": r["vuln_class"],
                    "label_id": r["label_id"],
                    "code_hash": r["_code_hash"],
                })
        print(f"Outliers log: {out_csv2}")

    print(f"\nOutput: {out_csv}")
    print(f"Duplicates log: {dup_csv}")


if __name__ == "__main__":
    main()
