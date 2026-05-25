"""
Step 11.1: Ghép feature CodeBERT (768-dim) + graph RFEMLP (128-dim) -> 896-dim.

Chỉ giữ mẫu có ĐỦ cả hai nhánh (cùng sample_id).

Usage (Colab):
    !python /content/drive/MyDrive/do_an/build_fusion_dataset.py \
        --seq_features   /content/drive/MyDrive/do_an/features_seq/all_features.npz \
        --graph_features /content/drive/MyDrive/do_an/runs/gcn_rfemlp/features_graph.npz \
        --labels_csv     /content/drive/MyDrive/do_an/labels_all_with_split.csv \
        --out_dir        /content/drive/MyDrive/do_an/fusion

Input:
    features_seq/all_features.npz          (bước 9.3 — extract_features.py)
    runs/gcn_rfemlp/features_graph.npz     (bước 10.5)
    metadata/labels_all_with_split.csv    (cột label_id, split)

Output:
    fusion/train.npz, val.npz, test.npz — mỗi file: sample_ids, X (N×fusion_vec_dim), y (label_id int)
    fusion/fusion_zscore.npz — mean, scale (fusion_vec_dim) từ StandardScaler fit trên train (Z-score / cột),
        bám mục chuẩn hóa Z-scaling trong Hussain et al. (Sci Rep 2024).
    fusion/fusion_input_meta.json — fusion_vec_dim, cách pad/truncate (đầu vào QCNN / fusion cố định).
    fusion/fusion_smote_meta.json — chỉ khi bật --smote (ablation): SMOTE trên vector train trước Z-score.

Cài: pip install -r requirements-fusion.txt  (imbalanced-learn)
"""

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

_SRC = Path(__file__).resolve().parent.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from label_rows import default_labels_csv  # noqa: E402


def _apply_smote_train(
    X: np.ndarray,
    y: np.ndarray,
    sample_ids: list,
    k_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, list, dict]:
    """SMOTE trên train fusion (vector thực); không áp dụng lên val/test."""
    try:
        from imblearn.over_sampling import SMOTE
    except ImportError as e:
        raise SystemExit(
            "Thiếu imbalanced-learn. Cài: pip install -r requirements-fusion.txt"
        ) from e

    counts = Counter(int(v) for v in y.tolist())
    min_count = min(counts.values()) if counts else 0
    k_eff = min(k_neighbors, max(1, min_count - 1))
    if min_count < 2:
        meta = {
            "applied": False,
            "reason": f"min_class_count={min_count} < 2",
            "class_counts_before": dict(sorted(counts.items())),
        }
        return X, y, sample_ids, meta

    smote = SMOTE(k_neighbors=k_eff, random_state=42)
    X_res, y_res = smote.fit_resample(X, y)
    n_syn = int(len(y_res) - len(y))
    res_ids = [f"fusion_smote_{i:07d}" for i in range(len(y_res))]
    meta = {
        "applied": True,
        "method": "imblearn.over_sampling.SMOTE",
        "k_neighbors_requested": k_neighbors,
        "k_neighbors_used": k_eff,
        "n_train_before": int(len(y)),
        "n_train_after": int(len(y_res)),
        "n_synthetic": n_syn,
        "class_counts_before": dict(sorted(counts.items())),
        "class_counts_after": dict(sorted(Counter(int(v) for v in y_res.tolist()).items())),
        "note": "SMOTE chỉ trên train fusion; Joern/CPG không nhân bản.",
    }
    return X_res, y_res, res_ids, meta


def _resize_fusion_vector(vec: np.ndarray, target_dim: int) -> np.ndarray:
    """Pad 0 hoặc cắt đầu vector để đạt đúng target_dim (trước khi fit/transform Z-score)."""
    d = int(vec.shape[0])
    if d == target_dim:
        return vec.astype(np.float64, copy=False)
    if d > target_dim:
        return vec[:target_dim].astype(np.float64, copy=False)
    out = np.zeros(target_dim, dtype=np.float64)
    out[:d] = vec.astype(np.float64, copy=False)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--seq_features",
        required=True,
        help="all_features.npz từ CodeBERT step 9.3",
    )
    parser.add_argument(
        "--graph_features",
        required=True,
        help="features_graph.npz từ RFEMLP step 10.5",
    )
    parser.add_argument(
        "--labels_csv",
        default=None,
        help="Mặc định: metadata/labels_pipeline.csv hoặc labels_all_with_split.csv (cùng thứ tự với extract_features + RFEMLP)",
    )
    parser.add_argument(
        "--no_train_balanced",
        action="store_true",
        help="Luôn dùng metadata/labels_all_with_split.csv.",
    )
    parser.add_argument("--out_dir", required=True)
    parser.add_argument(
        "--fusion_vec_dim",
        type=int,
        default=896,
        help="Chiều vector fusion cố định (768 CodeBERT + 128 graph = 896). Pad 0 / truncate nếu concat khác.",
    )
    parser.add_argument(
        "--no_zscore",
        action="store_true",
        help="Không áp dụng Z-score (StandardScaler) lên vector nối — chỉ dùng khi so sánh ablation.",
    )
    parser.add_argument(
        "--smote",
        dest="smote",
        action="store_true",
        help="Ablation: SMOTE trên train 896-d (~120k mẫu). Mặc định tắt — cân lớp qua class_weights trong train_fusion.",
    )
    parser.add_argument(
        "--no-smote",
        dest="smote",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.set_defaults(smote=False)
    parser.add_argument(
        "--smote_k",
        type=int,
        default=5,
        help="k_neighbors cho SMOTE (tự giảm nếu class thiểu có ít mẫu).",
    )
    args = parser.parse_args()

    _META = Path(__file__).resolve().parents[2] / "metadata"
    if args.labels_csv:
        labels_path = Path(args.labels_csv)
    elif args.no_train_balanced:
        labels_path = _META / "labels_all_with_split.csv"
    else:
        labels_path = default_labels_csv(_META)
        if labels_path.name == "labels_all_with_split.csv":
            print(
                "NOTE: Chưa có labels_pipeline.csv — fusion căn theo train gốc. "
                "Chạy scripts/balance_and_report.py để tạo pipeline + class_weights."
            )
    print(f"Labels CSV: {labels_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    seq_data = np.load(args.seq_features, allow_pickle=True)
    seq_ids = list(seq_data["sample_ids"])
    seq_feats = seq_data["features"]
    print(f"CodeBERT features: {seq_feats.shape} ({len(seq_ids)} samples)")

    graph_data = np.load(args.graph_features, allow_pickle=True)
    graph_ids = list(graph_data["sample_ids"])
    graph_feats = graph_data["features"]
    print(f"Graph features: {graph_feats.shape} ({len(graph_ids)} samples)")

    with open(labels_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    n = len(rows)
    if len(seq_ids) != n or len(graph_ids) != n:
        raise SystemExit(
            f"Cần cùng số mẫu theo thứ tự: labels={n}, seq={len(seq_ids)}, graph={len(graph_ids)}. "
            "Tạo lại JSONL (prepare_dataset), extract_features, RFEMLP features_graph với cùng labels_pipeline."
        )

    split_data = {"train": ([], [], []), "val": ([], [], []), "test": ([], [], [])}

    for i, r in enumerate(rows):
        sid = r["sample_id"]
        sid_s, sid_g = seq_ids[i], graph_ids[i]
        if sid != sid_s or sid != sid_g:
            print(
                f"WARN: dòng {i} sample_id CSV={sid!r} seq={sid_s!r} graph={sid_g!r} — vẫn ghép theo chỉ số i"
            )

        seq_vec = seq_feats[i]
        graph_vec = graph_feats[i]
        fused = np.concatenate([seq_vec, graph_vec])
        fused = _resize_fusion_vector(fused, args.fusion_vec_dim)

        sp = r["split"]
        label_id = int(r["label_id"])
        split_data[sp][0].append(sid)
        split_data[sp][1].append(fused)
        split_data[sp][2].append(label_id)

    print("\nĐã ghép fusion theo thứ tự dòng CSV = thứ tự seq + graph features.")

    train_ids, train_feats, train_labels = split_data["train"]
    if not train_ids:
        raise SystemExit("ERROR: Không có mẫu train cho fusion — kiểm tra features và CSV.")

    feat_dim = len(train_feats[0])
    X_train_raw = np.asarray(train_feats, dtype=np.float64)
    y_train = np.array(train_labels, dtype=np.int64)
    smote_meta: dict = {"applied": False, "reason": "disabled"}
    if args.smote:
        X_train_raw, y_train, train_ids, smote_meta = _apply_smote_train(
            X_train_raw, y_train, train_ids, args.smote_k
        )
        split_data["train"] = (train_ids, list(X_train_raw), list(y_train))
        smote_path = out_dir / "fusion_smote_meta.json"
        smote_path.write_text(json.dumps(smote_meta, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\nSMOTE train fusion: {smote_meta.get('n_train_before')} -> {smote_meta.get('n_train_after')} mẫu")
        print(f"  -> {smote_path}")
    else:
        print("\nSMOTE: tắt (--no-smote). Cân lớp fusion: class_weights trong train_fusion.py.")

    use_zscore = not args.no_zscore
    scaler = None
    if use_zscore:
        scaler = StandardScaler()
        scaler.fit(X_train_raw)
        scale_safe = np.clip(scaler.scale_, 1e-12, None)
        zpath = out_dir / "fusion_zscore.npz"
        np.savez(zpath, mean=scaler.mean_.astype(np.float64), scale=scale_safe.astype(np.float64))
        meta = {
            "method": "sklearn.preprocessing.StandardScaler",
            "fit_split": "train",
            "smote_before_fit": bool(args.smote and smote_meta.get("applied")),
            "feature_dim": int(feat_dim),
            "fusion_vec_dim": int(args.fusion_vec_dim),
            "paper_ref": "Hussain et al. Sci Rep 2024 — Z-scaling / normalization",
        }
        (out_dir / "fusion_zscore_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
        print(f"\nZ-score (StandardScaler) fit trên train: {X_train_raw.shape[0]} mẫu × {feat_dim} chiều")
        print(f"  -> {zpath}")

    for sp in ["train", "val", "test"]:
        ids, feats, labels = split_data[sp]
        if not ids:
            print(f"  {sp}: 0 samples -> (bỏ qua)")
            continue
        X = np.asarray(feats, dtype=np.float64)
        if scaler is not None:
            X = scaler.transform(X)
        X = X.astype(np.float32)
        y = np.array(labels, dtype=np.int64)

        out_path = out_dir / f"{sp}.npz"
        np.savez(out_path, sample_ids=np.array(ids), X=X, y=y)

        ctr = Counter(y.tolist())
        print(f"  {sp}: {len(ids)} samples, dim={X.shape[1]}, classes={dict(sorted(ctr.items()))}")
        print(f"       -> {out_path}")

    in_meta = {
        "fusion_vec_dim": int(args.fusion_vec_dim),
        "pad_side": "right_zero",
        "truncate_side": "head",
        "smote_train": bool(args.smote),
        "note": "Vector nối CodeBERT+graph resize về fusion_vec_dim; SMOTE (nếu bật) trước Z-score trên train.",
    }
    (out_dir / "fusion_input_meta.json").write_text(
        json.dumps(in_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"  -> {out_dir / 'fusion_input_meta.json'}")

    total = sum(len(split_data[sp][0]) for sp in split_data)
    print(f"\nTổng mẫu fusion: {total}")
    print(f"Feature dim: {feat_dim}, zscore_concat={use_zscore}")


if __name__ == "__main__":
    main()
