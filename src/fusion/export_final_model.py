"""
Step 11.3: Gom artifact inference vào một thư mục (multi-class; `num_classes` từ label_map / metrics).

Usage (Colab):
    !python /content/drive/MyDrive/do_an/export_final_model.py \\
        --base /content/drive/MyDrive/do_an

Cấu trúc kỳ vọng dưới --base:
    runs/codebert/best_model/           (9.2)
    runs/gcn/best_model.pt              (10.4)
    runs/gcn/features_gcn.npz           (10.4)
    runs/gcn_rfemlp/best_model.pt       (10.5)
    runs/gcn_rfemlp/rfe_feature_ranking.csv (10.5)
    runs/fusion/best_model.pt           (11.2)
    runs/fusion/metrics.json            (11.2)
    runs/fusion/qcnn_hparams.json       (11.2 — tùy chọn, trùng metrics)
    fusion/fusion_zscore.npz           (11.1 — hoặc copy vào runs/fusion/)
    labels_pipeline.csv (ưu tiên) hoặc labels_all_with_split.csv  (metadata/ hoặc gốc do_an)
    label_map.json                      (metadata — upload cùng các file graph)
    type_vocab.json                     (từ local sau 10.2 — upload lên do_an/)
    projection_matrix.npy               (từ local sau 10.2)
    node2vec_config.json                (khuyến nghị: cùng thư mục hoặc data/processed/node_embeddings/)

Output:
    runs/final_model/   — dùng cho predict (khi có script đồng bộ multi-class)
"""

import argparse
import csv
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler

_SRC = Path(__file__).resolve().parents[1]
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from codebert_max_length import resolve_max_length  # noqa: E402


def _metadata_dir_for_base(base: Path) -> Path:
    meta = base / "metadata"
    return meta if meta.is_dir() else base


def _find_fusion_zscore(base: Path, fusion_run: Path | None = None) -> Path | None:
    """Z-score fit từ build_fusion_dataset: ``fusion/`` hoặc ``fusion_no_smote/``."""
    candidates: list[Path] = []
    if fusion_run is not None:
        if fusion_run.name == "fusion_smote":
            candidates.append(base / "fusion_smote" / "fusion_zscore.npz")
        elif fusion_run.name in ("fusion_no_smote",):
            candidates.append(base / "fusion_no_smote" / "fusion_zscore.npz")
        else:
            candidates.append(base / "fusion" / "fusion_zscore.npz")
    candidates.extend(
        [
            base / "fusion" / "fusion_zscore.npz",
            base / "fusion_smote" / "fusion_zscore.npz",
            base / "fusion_no_smote" / "fusion_zscore.npz",
            base / "runs" / "fusion" / "fusion_zscore.npz",
        ]
    )
    seen: set[Path] = set()
    for p in candidates:
        if p in seen:
            continue
        seen.add(p)
        if p.exists():
            return p
    return None


def _find_labels_csv(base: Path) -> Path | None:
    """Ưu tiên labels_pipeline.csv (train oversampled) để khớp features_gcn.npz."""
    for p in (
        base / "labels_pipeline.csv",
        base / "metadata" / "labels_pipeline.csv",
        base / "labels_all_with_split.csv",
        base / "metadata" / "labels_all_with_split.csv",
    ):
        if p.exists():
            return p
    return None


def _find_node2vec_config(base: Path) -> Path | None:
    for p in (
        base / "node2vec_config.json",
        base / "data" / "processed" / "node_embeddings" / "node2vec_config.json",
    ):
        if p.exists():
            return p
    return None


def _find_type_vocab(base: Path) -> Path | None:
    for p in (
        base / "type_vocab.json",
        base / "metadata" / "type_vocab.json",
        base / "data" / "processed" / "node_embeddings" / "type_vocab.json",
    ):
        if p.exists():
            return p
    return None


def _find_projection_matrix(base: Path) -> Path | None:
    for p in (
        base / "projection_matrix.npy",
        base / "metadata" / "projection_matrix.npy",
        base / "data" / "processed" / "node_embeddings" / "projection_matrix.npy",
    ):
        if p.exists():
            return p
    return None


def _find_label_map(base: Path) -> Path | None:
    for p in (
        base / "label_map.json",
        base / "metadata" / "label_map.json",
    ):
        if p.exists():
            return p
    return None


def _resolve_gcn_run(base: Path) -> Path:
    """Ưu tiên runs/gcn_joern (pipeline Joern), fallback runs/gcn."""
    for name in ("gcn_joern", "gcn"):
        run = base / "runs" / name
        if (run / "best_model.pt").exists():
            return run
    return base / "runs" / "gcn_joern"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base",
        required=True,
        help="Thư mục gốc do_an trên Drive (chứa runs/, labels CSV, ...)",
    )
    parser.add_argument(
        "--fusion_dir",
        default="runs/fusion",
        help="Thư mục Fusion đã train (vd runs/fusion hoặc runs/fusion_qcnn), tương đối --base.",
    )
    parser.add_argument(
        "--out",
        default="runs/final_model",
        help="Thư mục export (vd runs/final_model_qcnn khi ablation QCNN).",
    )
    args = parser.parse_args()

    base = Path(args.base)
    fusion_run = Path(args.fusion_dir)
    if not fusion_run.is_absolute():
        fusion_run = base / fusion_run
    out = Path(args.out)
    if not out.is_absolute():
        out = base / out
    out.mkdir(parents=True, exist_ok=True)

    gcn_run = _resolve_gcn_run(base)

    type_vocab_src = _find_type_vocab(base)
    projection_src = _find_projection_matrix(base)
    label_map_src = _find_label_map(base)
    if type_vocab_src is None or projection_src is None or label_map_src is None:
        print("ERROR: Thiếu file graph predict (upload lên do_an/ hoặc metadata/):")
        if type_vocab_src is None:
            print("  type_vocab.json  (vd data/processed/node_embeddings/type_vocab.json)")
        if projection_src is None:
            print("  projection_matrix.npy")
        if label_map_src is None:
            print("  label_map.json  (vd metadata/label_map.json)")
        return

    sources = {
        "codebert_dir": base / "runs" / "codebert" / "best_model",
        "gcn_model": gcn_run / "best_model.pt",
        "gcn_features": gcn_run / "features_gcn.npz",
        "rfemlp_model": base / "runs" / "gcn_rfemlp" / "best_model.pt",
        "rfe_ranking": base / "runs" / "gcn_rfemlp" / "rfe_feature_ranking.csv",
        "fusion_model": fusion_run / "best_model.pt",
        "fusion_metrics": fusion_run / "metrics.json",
        "type_vocab": type_vocab_src,
        "projection": projection_src,
        "label_map": label_map_src,
    }
    fusion_qcnn_hparams = fusion_run / "qcnn_hparams.json"

    fusion_z_src = _find_fusion_zscore(base, fusion_run)
    labels_src = _find_labels_csv(base)
    if labels_src is None:
        print("ERROR: Không tìm thấy labels_pipeline.csv hoặc labels_all_with_split.csv dưới --base")
        return
    sources["labels_csv"] = labels_src
    print(f"Using labels: {labels_src}")

    missing = [k for k, v in sources.items() if not v.exists()]
    if missing:
        print("ERROR: Thiếu file:")
        for k in missing:
            print(f"  {k}: {sources[k]}")
        return

    codebert_out = out / "codebert"
    if codebert_out.exists():
        shutil.rmtree(codebert_out)
    shutil.copytree(sources["codebert_dir"], codebert_out)
    print("[1/10] Copied CodeBERT -> codebert/")

    shutil.copy2(sources["gcn_model"], out / "gcn_model.pt")
    print("[2/10] Copied GCN -> gcn_model.pt")

    shutil.copy2(sources["rfemlp_model"], out / "rfemlp_model.pt")
    print("[3/10] Copied RFEMLP -> rfemlp_model.pt")

    shutil.copy2(sources["fusion_model"], out / "fusion_model.pt")
    print("[4/10] Copied Fusion -> fusion_model.pt")

    mlp_hparams = fusion_run / "fusion_mlp_hparams.json"
    if fusion_qcnn_hparams.exists():
        shutil.copy2(fusion_qcnn_hparams, out / "qcnn_hparams.json")
        print("[4b/10] Copied qcnn_hparams.json")
    elif mlp_hparams.exists():
        shutil.copy2(mlp_hparams, out / "fusion_mlp_hparams.json")
        print("[4b/10] Copied fusion_mlp_hparams.json")
    else:
        print("[4b/10] (Hparams trong metrics.json / config.json)")

    if fusion_z_src is not None:
        shutil.copy2(fusion_z_src, out / "fusion_zscore.npz")
        print(f"[5/10] Copied fusion_zscore.npz từ {fusion_z_src}")
    else:
        print("[5/10] WARN: Không có fusion_zscore.npz — chạy build_fusion_dataset (Z-score) hoặc copy vào fusion/")

    shutil.copy2(sources["type_vocab"], out / "type_vocab.json")
    shutil.copy2(sources["projection"], out / "projection_matrix.npy")
    print("[6/10] Copied type_vocab.json + projection_matrix.npy")

    n2v_src = _find_node2vec_config(base)
    if n2v_src:
        shutil.copy2(n2v_src, out / "node2vec_config.json")
        print("[6b/10] Copied node2vec_config.json")
    else:
        print("[6b/10] WARN: Không có node2vec_config.json — predict dùng tham số node2vec mặc định")

    shutil.copy2(sources["label_map"], out / "label_map.json")
    print("[7/10] Copied label_map.json")

    rfe_mask = []
    with open(sources["rfe_ranking"], encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rfe_mask.append(bool(int(row["selected"])))
    rfe_mask = np.array(rfe_mask)
    np.save(out / "rfe_mask.npy", rfe_mask)
    print(f"[8/10] RFE mask: {rfe_mask.sum()}/{len(rfe_mask)} chiều")

    gcn_data = np.load(sources["gcn_features"], allow_pickle=True)
    gcn_ids = list(gcn_data["sample_ids"])
    gcn_feats = gcn_data["features"]

    with open(sources["labels_csv"], encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != len(gcn_ids):
        raise SystemExit(
            f"export_final_model: len(labels)={len(rows)} != len(features_gcn)={len(gcn_ids)}. "
            "Upload đúng labels_pipeline.csv khớp train_gcn."
        )

    train_feats = []
    for i, r in enumerate(rows):
        if r["split"] != "train":
            continue
        if r["sample_id"] != gcn_ids[i]:
            print(
                f"WARN export_final_model: dòng {i} sample_id CSV={r['sample_id']!r} "
                f"!= gcn={gcn_ids[i]!r}"
            )
        train_feats.append(gcn_feats[i])

    X_train_rfe = np.array(train_feats)[:, rfe_mask]
    scaler = StandardScaler()
    scaler.fit(X_train_rfe)
    np.savez(out / "scaler_params.npz", mean=scaler.mean_, scale=scaler.scale_)
    print(f"[9/10] StandardScaler nhánh graph (RFE) từ {len(train_feats)} mẫu train")

    gcn_metrics_path = sources["gcn_model"].parent / "metrics.json"
    gcn_block = {
        "hidden_dim": 128,
        "num_layers": 2,
        "dropout": 0.3,
        "biaff_dim": 64,
        "arch": "standard",
    }
    if gcn_metrics_path.is_file():
        with open(gcn_metrics_path, encoding="utf-8") as f:
            gm = json.load(f)
        hp = gm.get("hyperparams") or gm.get("gcn") or {}
        gcn_block.update({k: hp[k] for k in hp if k in gcn_block or k.startswith(("arch", "type_", "num_", "n2v", "in_dim", "node_features"))})
    n2v_cfg_path = _find_node2vec_config(base)
    if "in_dim" not in gcn_block:
        if n2v_cfg_path:
            with open(n2v_cfg_path, encoding="utf-8") as f:
                gcn_block["in_dim"] = int(json.load(f)["dimensions"])
        else:
            proj = np.load(sources["projection"])
            gcn_block["in_dim"] = int(proj.shape[1])
    graph_meta = base / "data" / "processed" / "graph" / "graph_dataset_meta.json"
    if graph_meta.is_file():
        with open(graph_meta, encoding="utf-8") as f:
            gmeta = json.load(f)
        gcn_block.setdefault("node_features", gmeta.get("node_features", "types"))

    with open(sources["fusion_metrics"], encoding="utf-8") as f:
        fusion_metrics = json.load(f)

    fm_cfg = fusion_metrics.get("config", {})
    fusion_head = fm_cfg.get("head") or "mlp"

    with open(sources["label_map"], encoding="utf-8") as f:
        label_map = json.load(f)

    num_classes = int(fm_cfg.get("num_classes") or len(label_map))

    cb_tok = "glmf"
    cb_tc = sources["codebert_dir"] / "tokenization_config.json"
    if cb_tc.exists():
        with open(cb_tc, encoding="utf-8") as f:
            cb_tok = json.load(f).get("tokenization", "glmf")

    zscore_ok = fusion_z_src is not None
    fusion_block: dict = {
        "head": fusion_head,
        "input_dim": int(fm_cfg.get("input_dim", 896)),
        "zscore_concat": zscore_ok,
    }
    if fusion_head == "mlp":
        fusion_block.update(
            {
                "hidden1": int(fm_cfg.get("hidden1", 512)),
                "hidden2": int(fm_cfg.get("hidden2", 256)),
                "dropout": float(fm_cfg.get("dropout", 0.3)),
            }
        )
        pipeline_title = "CodeBERT + GCN-RFEMLP + Fusion MLP (multi-class)"
        fusion_arch = (
            "- Fusion: nối vector cổ điển (mặc định 896-d) → **Z-score** → "
            f"**MLP** ({fusion_block['input_dim']}→{fusion_block['hidden1']}→{fusion_block['hidden2']}→{num_classes} lớp)"
        )
    elif fusion_head == "qcnn":
        fusion_block.update(
            {
                "n_qubits": int(fm_cfg.get("n_qubits", 4)),
                "n_qlayers": int(fm_cfg.get("n_qlayers", 2)),
                "seq_len": int(fm_cfg.get("seq_len", 8)),
                "d_model": int(fm_cfg.get("d_model", 64)),
                "n_heads": int(fm_cfg.get("n_heads", 4)),
                "classical_slots": int(fm_cfg.get("classical_slots", fm_cfg.get("seq_len", 8) - 1)),
                "attn_dropout": float(fm_cfg.get("attn_dropout", 0.1)),
            }
        )
        pipeline_title = "CodeBERT + GCN-RFEMLP + Fusion QCNN (multi-class)"
        fusion_arch = (
            "- Fusion: nối vector cổ điển (mặc định 896-d) → **Z-score** → "
            f"**QCNN (PennyLane)** + self-attention → {num_classes} lớp"
        )
    else:
        raise SystemExit(
            f"export_final_model: metrics.config.head={fusion_head!r} — hỗ trợ mlp hoặc qcnn."
        )

    config = {
        "pipeline": pipeline_title,
        "num_classes": num_classes,
        "codebert": {
            "max_length": resolve_max_length(
                metadata_dir=_metadata_dir_for_base(base),
                metrics_path=base / "runs" / "codebert" / "metrics.json",
            )[0],
            "feature_dim": 768,
            "tokenization": cb_tok,
        },
        "gcn": gcn_block,
        "rfemlp": {
            "in_dim": int(rfe_mask.sum()),
            "hidden_dim": 128,
        },
        "fusion": fusion_block,
        "label_map": label_map,
        "test_metrics": fusion_metrics.get("test", {}),
    }
    with open(out / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)

    t = fusion_metrics.get("test", {})
    acc = t.get("accuracy", "N/A")
    f1m = t.get("f1_macro", "N/A")
    model_card = f"""# Vulnerability type classifier (static, multi-class)

## Kiến trúc
- Nhánh chuỗi: CodeBERT fine-tuned → [CLS] 768-dim
- Nhánh graph: CPG → GCN → RFE+MLP → 128-dim
{fusion_arch}

## Kết quả test (Fusion, từ metrics.json)
- Accuracy:   {acc}
- F1 (macro): {f1m}

## Giới hạn
- Chỉ phản ánh phân bố SARD + Juliet trong tập train; class hiếm có thể yếu.

## Tham chiếu
Hussain et al. (2024) Scientific Reports — hybrid sequence + graph.
"""
    with open(out / "model_card.md", "w", encoding="utf-8") as f:
        f.write(model_card)
    print("[10/10] config.json + model_card.md")

    nfiles = sum(1 for _ in out.rglob("*") if _.is_file())
    print(f"\nXong: {nfiles} file trong {out}")


if __name__ == "__main__":
    main()
