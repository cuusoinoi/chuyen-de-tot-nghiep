"""
Step 13.2: Train Fusion classifier trên vector nối (CodeBERT + Graph).

Input:  fusion/train.npz, val.npz, test.npz (từ build_fusion_dataset.py)
Output: runs/fusion/best_model.pt, metrics.json, training_log.csv,
        confusion_matrix.png, per_class_metrics.csv
        (+ fusion_mlp_hparams.json hoặc qcnn_hparams.json tùy --head)

Usage (Colab):
    !python src/fusion/train_fusion.py \\
        --data_dir fusion \\
        --class_weights metadata/class_weights.json \\
        --metadata_dir metadata \\
        --out_dir runs/fusion

Mặc định --head mlp (896→512→256→num_classes). --head qcnn cần requirements-qcnn.txt.
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

_FUSION_DIR = Path(__file__).resolve().parent
_SRC = _FUSION_DIR.parent
for _p in (_FUSION_DIR, _SRC):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from torch.utils.data import DataLoader, TensorDataset

from class_config import ClassConfig, add_class_config_args, class_config_from_args, load_class_weights
from eval.plot_confusion import save_branch_confusion_png
from fusion_mlp import FusionMLP


def load_split(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    X = torch.tensor(data["X"], dtype=torch.float32)
    y = torch.tensor(data["y"], dtype=torch.long)
    return TensorDataset(X, y)


def evaluate_multiclass(model, loader, device, cfg: ClassConfig):
    model.eval()
    all_preds, all_labels = [], []
    n_cls = cfg.num_classes
    with torch.no_grad():
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(device)
            logits = model(X_batch)
            preds = logits.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y_batch.numpy())

    acc = accuracy_score(all_labels, all_preds)
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average="macro",
        zero_division=0,
        labels=list(range(n_cls)),
    )
    prec_pc, rec_pc, f1_pc, sup_pc = precision_recall_fscore_support(
        all_labels,
        all_preds,
        average=None,
        zero_division=0,
        labels=list(range(n_cls)),
    )
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(n_cls)))

    per_class = {}
    for i in range(n_cls):
        per_class[cfg.id_to_class[i]] = {
            "precision": round(float(prec_pc[i]), 4),
            "recall": round(float(rec_pc[i]), 4),
            "f1": round(float(f1_pc[i]), 4),
            "support": int(sup_pc[i]),
        }

    return {
        "accuracy": acc,
        "precision_macro": prec_m,
        "recall_macro": rec_m,
        "f1_macro": f1_m,
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def build_model(args, input_dim: int, num_classes: int, device: torch.device):
    head = args.head
    if head == "mlp":
        model = FusionMLP(
            input_dim=input_dim,
            hidden1=args.hidden1,
            hidden2=args.hidden2,
            num_classes=num_classes,
            dropout=args.dropout,
        ).to(device)
        hparams = model.to_hparams()
        hparams.update(
            {
                "loss": "CrossEntropyLoss",
                "optimizer": "Adam",
                "weight_decay": args.weight_decay,
                "lr": args.lr,
                "scheduler": "ReduceLROnPlateau",
                "scheduler_patience": args.scheduler_patience,
            }
        )
        return model, hparams, "mlp"

    if head == "qcnn":
        try:
            from qcnn_classifier import FusionQCNN
        except ImportError as e:
            raise SystemExit(
                "Thiếu qcnn_classifier.py trong src/fusion/ (upload cả thư mục fusion). "
                "Hoặc dùng --head mlp (mặc định) + requirements-fusion.txt, không cần PennyLane."
            ) from e
        model = FusionQCNN(
            input_dim=input_dim,
            n_qubits=args.n_qubits,
            n_qlayers=args.n_qlayers,
            seq_len=args.seq_len,
            d_model=args.d_model,
            n_heads=args.n_heads,
            n_classes=num_classes,
            attn_dropout=args.attn_dropout,
        ).to(device)
        hparams = model.to_hparams()
        hparams.update(
            {
                "attn_dropout": args.attn_dropout,
                "loss": "CrossEntropyLoss",
                "optimizer": "Adam",
                "weight_decay": 1e-4,
            }
        )
        return model, hparams, "qcnn"

    raise ValueError(f"Unknown --head {head!r}; use mlp or qcnn")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", required=True, help="Thư mục chứa train/val/test.npz")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--class_weights", default=None, help="JSON từ metadata/class_weights.json")
    parser.add_argument(
        "--head",
        choices=("mlp", "qcnn"),
        default="mlp",
        help="Fusion head: mlp (mặc định, LAN1-style) hoặc qcnn (PennyLane, ablation).",
    )
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch_size", type=int, default=None, help="MLP mặc định 64; QCNN mặc định 16.")
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-4,
        help="MLP trên vector đã trích (896-d): mặc định 1e-4 (nhỏ hơn 1e-3; CodeBERT dùng ~2e-5). Thử 2e-4 / 5e-5 nếu hội tụ chậm.",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=12,
        help="Early stopping val macro F1 (tăng khi --lr nhỏ).",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-4,
        dest="weight_decay",
    )
    parser.add_argument(
        "--scheduler-patience",
        type=int,
        default=4,
        dest="scheduler_patience",
        help="ReduceLROnPlateau: epoch val F1 không tăng trước khi LR ×0.5.",
    )
    parser.add_argument("--hidden1", type=int, default=512)
    parser.add_argument("--hidden2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--n_qubits", type=int, default=4)
    parser.add_argument("--n_qlayers", type=int, default=2)
    parser.add_argument("--seq_len", type=int, default=8)
    parser.add_argument("--d_model", type=int, default=64)
    parser.add_argument("--n_heads", type=int, default=4)
    parser.add_argument("--attn_dropout", type=float, default=0.1)
    parser.add_argument(
        "--log-every",
        type=int,
        default=None,
        help="In tiến độ mỗi N batch trong epoch (mặc định: 100 nếu --head qcnn, 0 nếu mlp).",
    )
    add_class_config_args(parser)
    args = parser.parse_args()

    if args.batch_size is None:
        args.batch_size = 16 if args.head == "qcnn" else 64
    if args.log_every is None:
        args.log_every = 100 if args.head == "qcnn" else 0

    cfg = class_config_from_args(args)
    num_classes = cfg.num_classes
    print(f"Class config: num_classes={num_classes} ({cfg.source})")
    print(f"Fusion head: {args.head}")

    data_dir = Path(args.data_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cw_list = load_class_weights(args.class_weights, num_classes)
    weights_tensor = None
    if cw_list is not None:
        weights_tensor = torch.tensor(cw_list, dtype=torch.float32)
        print(f"Loaded class weights from {args.class_weights}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    train_ds = load_split(data_dir / "train.npz")
    val_ds = load_split(data_dir / "val.npz")
    test_ds = load_split(data_dir / "test.npz")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    input_dim = int(train_ds[0][0].shape[0])
    print(
        f"Input dim: {input_dim}, Train: {len(train_ds)}, Val: {len(val_ds)}, Test: {len(test_ds)}"
    )

    model, hparams, head = build_model(args, input_dim, num_classes, device)

    if head == "qcnn":
        from qcnn_classifier import save_qcnn_hparams

        save_qcnn_hparams(out_dir / "qcnn_hparams.json", hparams)
    else:
        with open(out_dir / "fusion_mlp_hparams.json", "w", encoding="utf-8") as f:
            json.dump(hparams, f, indent=2, ensure_ascii=False)

    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=args.scheduler_patience,
        min_lr=1e-6,
    )
    cw_dev = weights_tensor.to(device) if weights_tensor is not None else None
    criterion = nn.CrossEntropyLoss(weight=cw_dev)

    best_f1 = 0.0
    patience_counter = 0
    log_rows = []

    n_batches = len(train_loader)
    print(f"\nTraining Fusion {head.upper()} — max {args.epochs} epochs, patience={args.patience}")
    print("(early stopping trên val macro F1)")
    if head == "qcnn":
        print(
            f"QCNN: PennyLane default.qubit chạy **CPU** (không dùng GPU A100 cho mạch lượng tử). "
            f"~{n_batches} batch/epoch (train sau SMOTE) — có thể **vài chục phút đến >1h/epoch**. "
            f"Tiến độ batch: mỗi {args.log_every} step."
        )
    print("-" * 70)

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        t_epoch = time.time()
        for step, (X_batch, y_batch) in enumerate(train_loader, 1):
            X_batch, y_batch = X_batch.to(device), y_batch.to(device)
            optimizer.zero_grad()
            logits = model(X_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y_batch)
            if args.log_every > 0 and step % args.log_every == 0:
                print(
                    f"  ep {epoch} batch {step}/{n_batches} "
                    f"loss={loss.item():.4f} ep_elapsed={time.time() - t_epoch:.0f}s"
                )

        avg_loss = total_loss / len(train_ds)
        val_metrics = evaluate_multiclass(model, val_loader, device, cfg)
        scheduler.step(val_metrics["f1_macro"])

        log_rows.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_loss, 5),
                "val_acc": round(val_metrics["accuracy"], 4),
                "val_prec_macro": round(val_metrics["precision_macro"], 4),
                "val_rec_macro": round(val_metrics["recall_macro"], 4),
                "val_f1_macro": round(val_metrics["f1_macro"], 4),
                "lr": optimizer.param_groups[0]["lr"],
            }
        )

        print(
            f"Epoch {epoch:3d} | loss={avg_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} val_f1_macro={val_metrics['f1_macro']:.4f} | "
            f"lr={optimizer.param_groups[0]['lr']:.1e}"
        )

        if val_metrics["f1_macro"] > best_f1:
            best_f1 = val_metrics["f1_macro"]
            patience_counter = 0
            torch.save(model.state_dict(), out_dir / "best_model.pt")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(
                    f"\nEarly stopping at epoch {epoch} (no improvement for {args.patience} epochs)"
                )
                break

    elapsed = time.time() - t0
    print(f"\nTraining done in {elapsed:.1f}s. Best val macro F1: {best_f1:.4f}")

    model.load_state_dict(torch.load(out_dir / "best_model.pt", weights_only=True))
    test_metrics = evaluate_multiclass(model, test_loader, device, cfg)

    print(f"\n{'=' * 50}")
    print("TEST (best model):")
    print(f"  Accuracy:        {test_metrics['accuracy']:.4f}")
    print(f"  Precision macro: {test_metrics['precision_macro']:.4f}")
    print(f"  Recall macro:    {test_metrics['recall_macro']:.4f}")
    print(f"  F1 macro:        {test_metrics['f1_macro']:.4f}")
    print(f"{'=' * 50}")

    cm_path = out_dir / "confusion_matrix.png"
    try:
        cm_path = save_branch_confusion_png(
            test_metrics["confusion_matrix"],
            out_dir,
            cfg,
            f"Fusion {head.upper()}",
        )
    except Exception as e:
        print(f"Warning: could not save confusion plot: {e}")

    per_csv = out_dir / "per_class_metrics.csv"
    with open(per_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1", "support"])
        for name, d in test_metrics["per_class"].items():
            w.writerow([name, d["precision"], d["recall"], d["f1"], d["support"]])

    config_block = {
        "head": head,
        "input_dim": input_dim,
        "num_classes": num_classes,
        "epochs_run": len(log_rows),
        "batch_size": args.batch_size,
        "lr": args.lr,
        "weight_decay": args.weight_decay,
        "scheduler_patience": args.scheduler_patience,
        "patience": args.patience,
        "class_weights_file": args.class_weights or "",
        "loss": "cross_entropy",
    }
    if head == "mlp":
        config_block.update(
            {
                "hidden1": args.hidden1,
                "hidden2": args.hidden2,
                "dropout": args.dropout,
            }
        )
    else:
        config_block.update(
            {
                "n_qubits": args.n_qubits,
                "n_qlayers": args.n_qlayers,
                "seq_len": args.seq_len,
                "d_model": args.d_model,
                "n_heads": args.n_heads,
                "classical_slots": getattr(model, "classical_slots", args.seq_len - 1),
                "attn_dropout": args.attn_dropout,
            }
        )

    all_metrics = {
        "best_val_f1_macro": round(best_f1, 4),
        "test": {
            "accuracy": round(test_metrics["accuracy"], 4),
            "precision_macro": round(test_metrics["precision_macro"], 4),
            "recall_macro": round(test_metrics["recall_macro"], 4),
            "f1_macro": round(test_metrics["f1_macro"], 4),
            "per_class": test_metrics["per_class"],
            "confusion_matrix": test_metrics["confusion_matrix"],
        },
        "config": config_block,
        "training_time_sec": round(elapsed, 1),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_metrics, f, indent=2, ensure_ascii=False)

    with open(out_dir / "training_log.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=log_rows[0].keys())
        writer.writeheader()
        writer.writerows(log_rows)

    print(f"\nSaved: {out_dir / 'best_model.pt'}")
    if head == "qcnn":
        print(f"Saved: {out_dir / 'qcnn_hparams.json'}")
    else:
        print(f"Saved: {out_dir / 'fusion_mlp_hparams.json'}")
    print(f"Saved: {out_dir / 'metrics.json'}")
    print(f"Saved: {out_dir / 'training_log.csv'}")
    print(f"Saved: {cm_path}")
    print(f"Saved: {per_csv}")


if __name__ == "__main__":
    main()
