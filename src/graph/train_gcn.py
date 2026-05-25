"""
Step 10.4: Train GCN (+ BiAffine trên cặp nút láng giềng) cho multi-class + trích vector đồ thị.

Kiến trúc: `gcn_model.GCNClassifier` — GCNConv → pooling nút + pooling cạnh (bilinear U,V ⊙) → fuse → graph_emb (hidden_dim) → classifier đa lớp (`num_classes` từ metadata).

Usage (Colab):
    !python train_gcn.py \
        --train /content/drive/MyDrive/do_an/graph/train.pt \
        --val   /content/drive/MyDrive/do_an/graph/val.pt \
        --test  /content/drive/MyDrive/do_an/graph/test.pt \
        --class_weights /content/drive/MyDrive/do_an/class_weights.json \
        --out   /content/drive/MyDrive/do_an/runs/gcn

Output:
    <out>/best_model.pt
    <out>/metrics.json         (includes confusion_matrix on test)
    <out>/confusion_matrix.png, confusion_matrix_normalized.png
    <out>/training_log.csv
    <out>/features_gcn.npz   (graph-level features for RFEMLP)
"""

import json
import csv
import argparse
import sys
from pathlib import Path

_GDIR = Path(__file__).resolve().parent
_SRC = _GDIR.parent
for _p in (_GDIR, _SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from eval.plot_confusion import save_branch_confusion_png
from gcn_model import build_gcn_model
from class_config import add_class_config_args, class_config_from_args, load_class_weights


def _repo_root_from_train_pt(train_pt: Path) -> Path:
    """data/processed/graph/train.pt → gốc do_an (hoặc repo)."""
    return train_pt.resolve().parent.parent.parent.parent


def _find_type_vocab_path(train_pt: Path, explicit: str | None) -> Path | None:
    if explicit:
        p = Path(explicit)
        return p if p.is_file() else None
    graph_dir = train_pt.resolve().parent
    root = _repo_root_from_train_pt(train_pt)
    for p in (
        graph_dir / "type_vocab.json",
        root / "type_vocab.json",
        root / "data" / "processed" / "node_embeddings" / "type_vocab.json",
    ):
        if p.is_file():
            return p
    return None


def _num_node_types_from_data(train_data: list) -> int:
    max_id = 0
    for d in train_data:
        if hasattr(d, "node_type") and d.node_type is not None and d.node_type.numel():
            max_id = max(max_id, int(d.node_type.max().item()))
    return max_id + 1


def _resolve_num_node_types(
    args,
    train_data: list,
    graph_meta_path: Path,
) -> tuple[int, str]:
    if graph_meta_path.is_file():
        with open(graph_meta_path, encoding="utf-8") as mf:
            gmeta = json.load(mf)
        if gmeta.get("num_node_types"):
            return int(gmeta["num_node_types"]), f"graph_dataset_meta.json ({graph_meta_path})"

    tv_path = _find_type_vocab_path(Path(args.train), args.type_vocab)
    if tv_path is not None:
        with open(tv_path, encoding="utf-8") as tvf:
            return len(json.load(tvf)), str(tv_path)

    n = _num_node_types_from_data(train_data)
    return n, f"max(node_type)+1 trên train ({n} — upload type_vocab.json khuyến nghị)"


def evaluate(model, loader, device, loss_fn):
    model.eval()
    all_preds, all_labels = [], []
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out, _ = model(batch)
            labels = batch.y.view(-1)
            loss = loss_fn(out, labels)
            total_loss += loss.item() * labels.size(0)
            total_samples += labels.size(0)
            preds = out.argmax(dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    avg_loss = total_loss / total_samples
    acc = accuracy_score(all_labels, all_preds)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    return {"loss": avg_loss, "accuracy": acc, "f1_macro": f1_macro,
            "preds": np.array(all_preds), "labels": np.array(all_labels)}


def extract_features(model, loader, device):
    model.eval()
    all_ids = []
    all_features = []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            _, graph_emb = model(batch)
            all_features.append(graph_emb.cpu().numpy())
            for i in range(len(batch.y)):
                all_ids.append(batch[i].sample_id)

    features = np.concatenate(all_features, axis=0)
    return all_ids, features


def train(args):
    cfg = class_config_from_args(args)
    num_classes = cfg.num_classes
    id_to_class = cfg.id_to_class
    print(f"Class config: num_classes={num_classes} ({cfg.source})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_data = torch.load(args.train, weights_only=False)
    val_data = torch.load(args.val, weights_only=False)
    test_data = torch.load(args.test, weights_only=False)

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=args.batch_size)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)

    cw_list = load_class_weights(args.class_weights, num_classes)
    if cw_list is not None:
        weights = torch.tensor(cw_list, dtype=torch.float32).to(device)
        print(f"Using class weights from {args.class_weights}")
    else:
        weights = None

    loss_kw = {"weight": weights}
    if args.label_smoothing > 0:
        loss_kw["label_smoothing"] = args.label_smoothing
    loss_fn = nn.CrossEntropyLoss(**loss_kw)

    sample0 = train_data[0]
    in_dim = sample0.x.size(1)
    has_edge_type = hasattr(sample0, "edge_type") and sample0.edge_type is not None
    arch = args.arch
    if arch == "auto":
        arch = "joern_rgcn" if has_edge_type else "standard"

    graph_meta_path = Path(args.train).parent / "graph_dataset_meta.json"
    num_node_types, types_source = _resolve_num_node_types(args, train_data, graph_meta_path)
    n2v_dim = 0
    if graph_meta_path.is_file():
        with open(graph_meta_path, encoding="utf-8") as mf:
            gmeta = json.load(mf)
        n2v_dim = int(gmeta.get("n2v_dim", 0))
    elif hasattr(sample0, "n2v_dim"):
        n2v_dim = int(sample0.n2v_dim)

    if arch == "joern_rgcn" and not has_edge_type:
        raise SystemExit(
            "arch=joern_rgcn cần edge_type trên Data. "
            "Chạy lại: python src/graph/prepare_graph_dataset.py --node-features learned_concat"
        )

    model = build_gcn_model(
        arch,
        num_classes=num_classes,
        num_node_types=num_node_types,
        type_embed_dim=args.type_embed_dim,
        n2v_dim=n2v_dim,
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        biaff_dim=args.biaff_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = None
    if args.scheduler == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="max", factor=0.5, patience=3, min_lr=1e-5
        )
    elif args.scheduler == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=1e-5
        )

    print(f"Train: {len(train_data)} | Val: {len(val_data)} | Test: {len(test_data)}")
    print(f"GCN arch: {arch}")
    print(f"num_node_types: {num_node_types} (from {types_source})")
    print(
        f"x dim: {in_dim} | type_embed: {args.type_embed_dim} | n2v_dim: {n2v_dim} | "
        f"Hidden: {args.hidden_dim} | Layers: {args.num_layers} | BiAffine: {args.biaff_dim}"
    )
    print(f"Num classes: {num_classes}")
    if args.label_smoothing > 0:
        print(f"Label smoothing: {args.label_smoothing}")
    if scheduler is not None:
        print(f"LR scheduler: {args.scheduler}")
    print("-" * 60)

    best_val_f1 = 0.0
    patience_counter = 0
    log_rows = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for batch in train_loader:
            batch = batch.to(device)
            out, _ = model(batch)
            loss = loss_fn(out, batch.y.view(-1))
            optimizer.zero_grad()
            loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            running_loss += loss.item() * batch.y.size(0)

        avg_train_loss = running_loss / len(train_data)
        val_metrics = evaluate(model, val_loader, device, loss_fn)

        log_rows.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["accuracy"], 4),
            "val_f1_macro": round(val_metrics["f1_macro"], 4),
        })

        lr_now = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1_macro={val_metrics['f1_macro']:.4f} | lr={lr_now:.2e}"
        )

        if scheduler is not None:
            if args.scheduler == "plateau":
                scheduler.step(val_metrics["f1_macro"])
            else:
                scheduler.step()

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            patience_counter = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
            print(f"  -> Saved best model (val_f1_macro={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Training log
    log_csv = out_dir / "training_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "val_f1_macro"])
        w.writeheader()
        for row in log_rows:
            w.writerow(row)

    # Test evaluation
    print("\n" + "=" * 60)
    print("Loading best model for test evaluation...")
    model.load_state_dict(torch.load(out_dir / "best_model.pt", weights_only=True))
    test_metrics = evaluate(model, test_loader, device, loss_fn)

    target_names = cfg.class_names()
    report = classification_report(
        test_metrics["labels"], test_metrics["preds"],
        target_names=target_names, digits=4, zero_division=0,
    )
    print(f"TEST RESULTS:")
    print(f"  Accuracy:   {test_metrics['accuracy']:.4f}")
    print(f"  F1_macro:   {test_metrics['f1_macro']:.4f}")
    print(f"\n{report}")

    # Save metrics
    per_class = precision_recall_fscore_support(
        test_metrics["labels"], test_metrics["preds"],
        labels=list(range(num_classes)), zero_division=0,
    )
    per_class_dict = {}
    for i in range(num_classes):
        per_class_dict[id_to_class[i]] = {
            "precision": round(float(per_class[0][i]), 4),
            "recall": round(float(per_class[1][i]), 4),
            "f1": round(float(per_class[2][i]), 4),
            "support": int(per_class[3][i]),
        }

    cm = confusion_matrix(
        test_metrics["labels"],
        test_metrics["preds"],
        labels=list(range(num_classes)),
    )

    hyperparams = {
        "arch": arch,
        "in_dim": in_dim,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "dropout": args.dropout,
        "biaff_dim": args.biaff_dim,
        "type_embed_dim": args.type_embed_dim,
        "num_node_types": num_node_types,
        "n2v_dim": n2v_dim,
        "lr": args.lr,
        "batch_size": args.batch_size,
        "weight_decay": args.weight_decay,
        "label_smoothing": args.label_smoothing,
        "scheduler": args.scheduler,
        "grad_clip": args.grad_clip,
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump({
            "num_classes": num_classes,
            "test_accuracy": round(test_metrics["accuracy"], 4),
            "test_f1_macro": round(test_metrics["f1_macro"], 4),
            "best_val_f1_macro": round(best_val_f1, 4),
            "per_class": per_class_dict,
            "confusion_matrix": cm.tolist(),
            "hyperparams": hyperparams,
            "gcn": hyperparams,
        }, f, indent=2, ensure_ascii=False)

    save_branch_confusion_png(cm, out_dir, cfg, "GCN-only")

    # Extract graph features for RFEMLP
    print("\nExtracting graph features...")
    all_loader = DataLoader(train_data + val_data + test_data, batch_size=args.batch_size)
    sample_ids, features = extract_features(model, all_loader, device)

    np.savez(
        out_dir / "features_gcn.npz",
        sample_ids=np.array(sample_ids),
        features=features,
    )

    print(f"Features shape: {features.shape}")
    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--class_weights", default=None)
    parser.add_argument("--hidden_dim", type=int, default=128)
    parser.add_argument(
        "--biaff_dim",
        type=int,
        default=64,
        help="Chiều chiếu BiAffine trên cạnh (U,V rồi ⊙); gộp mean theo đồ thị.",
    )
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument(
        "--arch",
        choices=("auto", "standard", "joern_rgcn"),
        default="auto",
        help="joern_rgcn: AST/CFG/DDG/CDG + embedding type (cần prepare learned_concat).",
    )
    parser.add_argument("--type-embed-dim", type=int, default=96)
    parser.add_argument("--type-vocab", default=None, help="type_vocab.json (mặc định: node_embeddings/)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument(
        "--label-smoothing",
        type=float,
        default=0.0,
        help="CrossEntropy label smoothing (thử 0.05–0.1 nếu overfit lớp hiếm).",
    )
    parser.add_argument(
        "--scheduler",
        choices=("none", "plateau", "cosine"),
        default="none",
        help="plateau: giảm LR khi val F1 plateau; cosine: theo epoch.",
    )
    parser.add_argument(
        "--grad-clip",
        type=float,
        default=1.0,
        help="Max grad norm (0 = tắt). Mặc định 1.0 cho R-GCN ổn định.",
    )
    add_class_config_args(parser)
    args = parser.parse_args()
    train(args)
