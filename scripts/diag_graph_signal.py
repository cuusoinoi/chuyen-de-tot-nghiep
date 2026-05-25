"""Quick check: do node2vec graph features correlate with labels?"""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
EMB = ROOT / "data/processed/node_embeddings"
CPG = ROOT / "data/interim/cpg"
CSV = ROOT / "metadata/labels_all_with_split.csv"


def load_mean_n2v(split: str, limit: int | None = None):
    X, y = [], []
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            p = EMB / f"{r['sample_id']}_nodes.npy"
            if not p.exists():
                continue
            X.append(np.load(p).mean(axis=0))
            y.append(int(r["label_id"]))
            if limit and len(y) >= limit:
                break
    return np.stack(X), np.array(y)


def main():
    print("graph.npy files:", len(list(EMB.glob("*_graph.npy"))))
    Xtr, ytr = load_mean_n2v("train")
    Xva, yva = load_mean_n2v("val")
    print(f"train {Xtr.shape}, val {Xva.shape}, dim={Xtr.shape[1]}")

    clf = LogisticRegression(max_iter=500, n_jobs=-1, class_weight="balanced")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xva)
    print(
        "LR mean-node2vec val:",
        "acc", round(accuracy_score(yva, pred), 4),
        "f1_macro", round(f1_score(yva, pred, average="macro"), 4),
    )

    # type histogram (top-K types)
    type_counts: Counter[str] = Counter()
    with open(CSV, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            p = CPG / f"{r['sample_id']}.json"
            if not p.exists():
                continue
            for n in json.load(open(p, encoding="utf-8"))["nodes"]:
                type_counts[n.get("type", "") or ""] += 1
    top_types = [t for t, _ in type_counts.most_common(80)]

    def type_hist(split: str):
        X, y = [], []
        with open(CSV, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["split"] != split:
                    continue
                p = CPG / f"{r['sample_id']}.json"
                if not p.exists():
                    continue
                cnt = Counter(
                    n.get("type", "") for n in json.load(open(p, encoding="utf-8"))["nodes"]
                )
                X.append([cnt.get(t, 0) for t in top_types])
                y.append(int(r["label_id"]))
        return np.array(X, dtype=np.float32), np.array(y)

    Xtr2, ytr2 = type_hist("train")
    Xva2, yva2 = type_hist("val")
    clf3 = LogisticRegression(max_iter=500, class_weight="balanced")
    clf3.fit(Xtr2, ytr2)
    pred3 = clf3.predict(Xva2)
    print(
        "LR type-histogram (top80) val:",
        "acc", round(accuracy_score(yva2, pred3), 4),
        "f1_macro", round(f1_score(yva2, pred3, average="macro"), 4),
    )


if __name__ == "__main__":
    main()
