"""
Step 6: Split dataset into train/val/test (70/15/15).

- Split by group_id (samples in the same group stay together)
- Stratify by label_id (preserve class ratios in each split)
- random_state=42

Input:  metadata/labels_all_clean.csv
Output: metadata/labels_all_with_split.csv

Usage:
  python scripts/split_dataset.py
"""

import csv
import argparse
from pathlib import Path
from collections import defaultdict, Counter

from sklearn.model_selection import train_test_split


def _can_stratify(labels: list) -> bool:
    """sklearn stratify yêu cầu mỗi lớp có ít nhất 2 phần tử."""
    if not labels:
        return False
    return all(n >= 2 for n in Counter(labels).values())


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Split dataset 70/15/15")
    parser.add_argument("--meta_dir", type=Path, default=repo / "metadata")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    meta = Path(args.meta_dir)
    in_csv = meta / "labels_all_clean.csv"

    with open(in_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    # Build group -> rows mapping
    group_rows = defaultdict(list)
    for r in rows:
        group_rows[r["group_id"]].append(r)

    groups = list(group_rows.keys())

    # For stratification: use the most common vuln_class in each group
    group_labels = []
    for g in groups:
        classes = [r["vuln_class"] for r in group_rows[g]]
        counter = Counter(classes)
        # Prefer the vuln class over "safe" for stratification
        non_safe = [(cls, cnt) for cls, cnt in counter.items() if cls != "safe"]
        if non_safe:
            group_labels.append(max(non_safe, key=lambda x: x[1])[0])
        else:
            group_labels.append("safe")

    print(f"Total samples: {len(rows)}")
    print(f"Unique groups: {len(groups)}")

    # Check if any class has too few groups for stratification
    label_counter = Counter(group_labels)
    print(f"\nGroups per vuln_class:")
    for cls, cnt in label_counter.most_common():
        print(f"  {cls:<24s}: {cnt:>5d} groups")

    strat_ok = _can_stratify(group_labels)
    if not strat_ok:
        undersized = [c for c, n in label_counter.items() if n < 2]
        print(
            f"\nStratify tắt (các lớp chỉ có 1 group: {', '.join(sorted(undersized))}). "
            "Chia ngẫu nhiên theo group_id."
        )

    # First split: train vs (val+test)
    val_test_ratio = 1.0 - args.train_ratio
    g_train, g_valtest, gl_train, gl_valtest = train_test_split(
        groups, group_labels,
        test_size=val_test_ratio,
        stratify=group_labels if strat_ok else None,
        random_state=args.seed,
    )

    # Second split: val vs test (50/50 of the remaining)
    val_fraction = args.val_ratio / val_test_ratio
    strat2 = gl_valtest if _can_stratify(gl_valtest) else None
    if strat_ok and strat2 is None:
        print(
            "Stratify tắt ở lần chia val/test (một số lớp quá hiếm trong tập val+test)."
        )
    g_val, g_test, _, _ = train_test_split(
        g_valtest, gl_valtest,
        test_size=(1.0 - val_fraction),
        stratify=strat2,
        random_state=args.seed,
    )

    train_set = set(g_train)
    val_set = set(g_val)
    test_set = set(g_test)

    for r in rows:
        g = r["group_id"]
        if g in train_set:
            r["split"] = "train"
        elif g in val_set:
            r["split"] = "val"
        else:
            r["split"] = "test"

    # Per-split stats
    print(f"\n{'='*60}")
    for sp in ["train", "val", "test"]:
        subset = [r for r in rows if r["split"] == sp]
        grps = len(set(r["group_id"] for r in subset))
        cls_counts = Counter(r["vuln_class"] for r in subset)
        print(f"\n{sp.upper()} — {len(subset)} samples, {grps} groups")
        for cls, cnt in cls_counts.most_common():
            print(f"  {cls:<24s}: {cnt:>5d}")

    # Write output
    fieldnames = list(rows[0].keys())
    if "split" not in fieldnames:
        fieldnames.append("split")

    out_csv = meta / "labels_all_with_split.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"\nOutput: {out_csv}")


if __name__ == "__main__":
    main()
