"""
Step 10.5: RFEMLP — RFE (DecisionTree) + MLP trên vector GCN (multi-class; `num_classes` từ metadata).

Khớp tinh thần Hussain et al. (Sci Rep 2024):
  - **RFE** với **Decision Tree** (giữ nguyên).
  - **MLP**: ReLU + đầu ra lớp cuối; softmax khi dùng MSE trên one-hot (xem dưới).

**Mâu thuẫn nội bộ trong bài báo (cần nêu trong luận văn):**
  - **Bảng thử optimizer–loss / “selection 7”**: SGD + **MSE** trên xác suất (softmax) so với one-hot.
  - **Experimental setup** (một đoạn khác): **cross-entropy**, SGD **momentum 0.9**, learning rate **0.005**.
  - Đoạn mô tả siêu tham số MLP trong bài còn nêu **lr = 0.0005**, **300 epochs**, **neurons 128**, **early stopping 30**, batch (bài nêu 32 ở CodeBERT; pipeline graph dùng **64** làm mặc định có thể chỉnh).

**Lựa chọn mặc định của đồ án (ưu tiên reproducibility đa lớp lệch):**
  - `--loss ce` (**CrossEntropyLoss** + `class_weights` nếu có): ổn định hơn MSE cho đa lớp.
  - `--loss mse`: tái lập gần **Table 2 / selection 7** (SGD + MSE trên softmax vs one-hot); dùng cho so sánh / ablation.
  - **SGD + momentum 0.9** (theo experimental setup) cho cả hai chế độ; **lr mặc định 0.0005** theo đoạn siêu tham số MLP trong bài. Muốn sát đoạn experimental setup (0.005): `--lr 0.005`.

Usage (Colab):
    !python train_rfemlp.py \
        --gcn_features .../features_gcn.npz \
        --labels_csv   .../metadata/labels_pipeline.csv \
        --class_weights .../class_weights.json \
        --loss ce \
        --out .../runs/gcn_rfemlp

Output:
    <out>/best_model.pt, metrics.json (confusion_matrix), training_log.csv,
    confusion_matrix.png, confusion_matrix_normalized.png,
    rfe_feature_ranking.csv, features_graph.npz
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
from sklearn.feature_selection import RFE
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from eval.plot_confusion import save_branch_confusion_png
from class_config import add_class_config_args, class_config_from_args, load_class_weights
from label_rows import default_labels_csv

class RFEMLP(nn.Module):
    def __init__(self, in_dim, hidden_dim=128, num_classes: int = 12):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim // 2, num_classes),
        )
        self.feature_layer = nn.Sequential(*list(self.net.children())[:3])

    def forward(self, x):
        return self.net(x)

    def extract_features(self, x):
        return self.feature_layer(x)


def train_mlp(X_train, y_train, X_val, y_val, args, num_classes: int, class_weights_tensor=None):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_dim = X_train.shape[1]

    model = RFEMLP(in_dim, args.hidden_dim, num_classes).to(device)
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=args.lr,
        momentum=args.momentum,
    )

    use_ce = getattr(args, "loss", "ce") == "ce"

    if use_ce:
        # Multi-class + imbalance: weighted CE works better than MSE+one-hot
        cw = class_weights_tensor.to(device) if class_weights_tensor is not None else None
        criterion = nn.CrossEntropyLoss(weight=cw)
    else:
        criterion = nn.MSELoss()

    X_train_t = torch.tensor(X_train, dtype=torch.float32).to(device)
    y_train_t = torch.tensor(y_train, dtype=torch.long).to(device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32).to(device)

    y_train_onehot = None
    if not use_ce:
        y_train_onehot = torch.zeros(len(y_train), num_classes, device=device)
        y_train_onehot.scatter_(1, y_train_t.unsqueeze(1), 1.0)

    best_val_f1 = 0.0
    patience_counter = 0
    best_state = None
    log_rows = []
    batch_size = args.batch_size
    n = len(X_train_t)

    for epoch in range(1, args.mlp_epochs + 1):
        model.train()
        perm = torch.randperm(n, device=device)
        running_loss = 0.0

        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            xb = X_train_t[idx]
            if use_ce:
                yb = y_train_t[idx]
                out = model(xb)
                loss = criterion(out, yb)
            else:
                yb = y_train_onehot[idx]
                out = model(xb)
                out = torch.softmax(out, dim=1)
                loss = criterion(out, yb)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * len(idx)

        avg_loss = running_loss / n

        model.eval()
        with torch.no_grad():
            val_out = model(X_val_t)
            val_preds = val_out.argmax(dim=1).cpu().numpy()

        acc = accuracy_score(y_val, val_preds)
        _, _, f1_macro, _ = precision_recall_fscore_support(
            y_val, val_preds, average="macro", zero_division=0
        )

        log_rows.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 4),
            "val_acc": round(acc, 4),
            "val_f1_macro": round(f1_macro, 4),
        })

        if epoch % 50 == 0 or epoch == 1:
            print(f"  Epoch {epoch}/{args.mlp_epochs} | loss={avg_loss:.4f} | val_acc={acc:.4f} | val_f1_macro={f1_macro:.4f}")

        if f1_macro > best_val_f1:
            best_val_f1 = f1_macro
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    if best_state:
        model.load_state_dict(best_state)
    model = model.to(device)

    return model, log_rows, best_val_f1


def main():
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--gcn_features", required=True)
    parser.add_argument(
        "--labels_csv",
        default=None,
        help="Mặc định: metadata/labels_pipeline.csv (sau balance) hoặc labels_all_with_split.csv",
    )
    parser.add_argument(
        "--no_train_balanced",
        action="store_true",
        help="Luôn dùng metadata/labels_all_with_split.csv.",
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--class_weights", default=None)
    parser.add_argument("--rfe_n_features", type=int, default=64)
    parser.add_argument(
        "--hidden_dim",
        type=int,
        default=128,
        help="Kích thước lớp ẩn MLP đầu (bài: neurons=128).",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Learning rate SGD. Bài nêu 0.0005 trong mô tả MLP; một đoạn experimental setup dùng 0.005 — thử bằng --lr 0.005 nếu cần.",
    )
    parser.add_argument(
        "--momentum",
        type=float,
        default=0.9,
        help="SGD momentum (theo experimental setup trong bài, khi dùng cross-entropy).",
    )
    parser.add_argument(
        "--mlp_epochs",
        type=int,
        default=300,
        help="Số epoch tối đa (bài: 300).",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=64,
        help="Batch size MLP (mặc định 64; có thể giảm nếu VRAM hẹp).",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=30,
        help="Early stopping theo val macro F1 (bài: early stopping = 30).",
    )
    parser.add_argument(
        "--loss",
        choices=("ce", "mse"),
        default="ce",
        help=(
            "ce: CrossEntropyLoss (+ class_weights) — khuyến nghị đồ án đa lớp, tránh mâu thuẫn MSE vs softmax. "
            "mse: SGD + MSE(softmax(out), one_hot) — gần Table 2 'selection 7' trong bài; ablation / so sánh."
        ),
    )
    add_class_config_args(parser)
    args = parser.parse_args()

    _META = Path(__file__).resolve().parents[2] / "metadata"

    cfg = class_config_from_args(args)
    num_classes = cfg.num_classes
    id_to_class = cfg.id_to_class
    print(f"Class config: num_classes={num_classes} ({cfg.source})")

    if args.labels_csv:
        labels_path = Path(args.labels_csv)
    elif args.no_train_balanced:
        labels_path = _META / "labels_all_with_split.csv"
    else:
        labels_path = default_labels_csv(_META)
        if labels_path.name == "labels_all_with_split.csv":
            print(
                "NOTE: Chưa có labels_pipeline.csv — RFEMLP căn theo train gốc. "
                "Chạy scripts/balance_and_report.py để oversample train."
            )
    print(f"Labels CSV: {labels_path}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    cw_list = load_class_weights(args.class_weights, num_classes)
    class_weights_tensor = None
    if cw_list is not None:
        class_weights_tensor = torch.tensor(cw_list, dtype=torch.float32)
        print(f"Loaded class weights from {args.class_weights}")

    # Load GCN features (thứ tự dòng khớp prepare_graph → train_gcn: train → val → test)
    data = np.load(args.gcn_features, allow_pickle=True)
    sample_ids = list(data["sample_ids"])
    features = data["features"]
    print(f"Loaded GCN features: {features.shape}")

    with open(labels_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    if len(rows) != len(sample_ids):
        raise SystemExit(
            f"Lệch số mẫu: labels={len(rows)} vs features_gcn.npz={len(sample_ids)}. "
            "Phải dùng cùng file nhãn đã tạo train.pt (khuyến nghị metadata/labels_pipeline.csv) "
            "và features_gcn từ train_gcn mới nhất."
        )

    split_data = {"train": ([], []), "val": ([], []), "test": ([], [])}
    split_ids = {"train": [], "val": [], "test": []}

    for i, r in enumerate(rows):
        sid_csv = r["sample_id"]
        sid_g = sample_ids[i]
        if sid_csv != sid_g:
            print(
                f"WARN: sample_id dòng {i} khác nhau: CSV={sid_csv!r} vs features_gcn={sid_g!r}"
            )
        sp = r["split"]
        split_data[sp][0].append(features[i])
        split_data[sp][1].append(int(r["label_id"]))
        split_ids[sp].append(sid_csv)

    X_train = np.array(split_data["train"][0])
    y_train = np.array(split_data["train"][1])
    X_val = np.array(split_data["val"][0])
    y_val = np.array(split_data["val"][1])
    X_test = np.array(split_data["test"][0])
    y_test = np.array(split_data["test"][1])

    print(f"Train: {X_train.shape} | Val: {X_val.shape} | Test: {X_test.shape}")

    # RFE
    print(f"\nRunning RFE (keeping {args.rfe_n_features} features)...")
    dt = DecisionTreeClassifier(random_state=42)
    n_to_select = min(args.rfe_n_features, X_train.shape[1])
    rfe = RFE(estimator=dt, n_features_to_select=n_to_select, step=0.1)
    rfe.fit(X_train, y_train)

    selected_mask = rfe.support_
    feature_ranking = rfe.ranking_
    print(f"  Selected {selected_mask.sum()} / {len(selected_mask)} features")

    ranking_csv = out_dir / "rfe_feature_ranking.csv"
    with open(ranking_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["feature_idx", "ranking", "selected"])
        for i, (rank, sel) in enumerate(zip(feature_ranking, selected_mask)):
            w.writerow([i, rank, int(sel)])

    X_train_rfe = X_train[:, selected_mask]
    X_val_rfe = X_val[:, selected_mask]
    X_test_rfe = X_test[:, selected_mask]

    scaler = StandardScaler()
    X_train_rfe = scaler.fit_transform(X_train_rfe)
    X_val_rfe = scaler.transform(X_val_rfe)
    X_test_rfe = scaler.transform(X_test_rfe)

    # Train MLP
    if args.loss == "ce":
        loss_desc = "CrossEntropy (+ class weights nếu có) — mặc định đồ án"
    else:
        loss_desc = "SGD + MSE(softmax, one-hot) — gần Table 2 selection 7"
    print(
        f"\nTraining RFEMLP ({loss_desc}, SGD lr={args.lr}, momentum={args.momentum}, "
        f"epochs={args.mlp_epochs}, batch={args.batch_size}, patience={args.patience})..."
    )
    model, log_rows, best_val_f1 = train_mlp(
        X_train_rfe, y_train, X_val_rfe, y_val, args, num_classes,
        class_weights_tensor=class_weights_tensor,
    )

    log_csv = out_dir / "training_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_acc", "val_f1_macro"])
        w.writeheader()
        for row in log_rows:
            w.writerow(row)

    torch.save(model.state_dict(), out_dir / "best_model.pt")

    # Test evaluation
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test_rfe, dtype=torch.float32).to(device)
        test_out = model(X_test_t)
        test_preds = test_out.argmax(dim=1).cpu().numpy()

    acc = accuracy_score(y_test, test_preds)
    _, _, f1_macro, _ = precision_recall_fscore_support(
        y_test, test_preds, average="macro", zero_division=0
    )

    target_names = cfg.class_names()
    report = classification_report(
        y_test, test_preds,
        target_names=target_names, digits=4, zero_division=0,
    )

    print(f"\nTEST RESULTS (GCN-RFEMLP):")
    print(f"  Accuracy:   {acc:.4f}")
    print(f"  F1_macro:   {f1_macro:.4f}")
    print(f"\n{report}")

    per_class = precision_recall_fscore_support(
        y_test, test_preds,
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
        y_test, test_preds, labels=list(range(num_classes)),
    )

    metrics = {
        "num_classes": num_classes,
        "test_accuracy": round(acc, 4),
        "test_f1_macro": round(f1_macro, 4),
        "best_val_f1_macro": round(best_val_f1, 4),
        "rfe_features_selected": int(selected_mask.sum()),
        "loss": args.loss,
        "class_weights_file": args.class_weights or "",
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "hyperparams": {
            "lr": args.lr,
            "momentum": args.momentum,
            "mlp_epochs_cap": args.mlp_epochs,
            "batch_size": args.batch_size,
            "patience": args.patience,
            "hidden_dim": args.hidden_dim,
            "rfe_n_features": args.rfe_n_features,
        },
        "paper_note": (
            "Hussain et al.: RFE+DT; Table 2 thử SGD+MSE ('selection 7'); "
            "một đoạn experimental setup nêu cross-entropy + momentum 0.9 + lr 0.005 — "
            "mâu thuẫn với MSE. Đồ án mặc định --loss ce; --loss mse để gần selection 7 (ablation)."
        ),
        "thesis_default_rationale": (
            "Cross-entropy đa lớp + class weights ổn định hơn MSE+one-hot khi mất cân bằng; "
            "lr=5e-4 và 300 epochs/early stopping 30 bám mô tả siêu tham số MLP trong bài."
        ),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    save_branch_confusion_png(cm, out_dir, cfg, "GCN → RFEMLP")

    # Extract final features for fusion
    print("\nExtracting final graph features for fusion...")
    all_ids = split_ids["train"] + split_ids["val"] + split_ids["test"]
    X_all_rfe = np.vstack([X_train_rfe, X_val_rfe, X_test_rfe])
    X_all_t = torch.tensor(X_all_rfe, dtype=torch.float32).to(device)

    with torch.no_grad():
        final_features = model.extract_features(X_all_t).cpu().numpy()

    np.savez(
        out_dir / "features_graph.npz",
        sample_ids=np.array(all_ids),
        features=final_features,
    )

    print(f"Final features shape: {final_features.shape}")
    print(f"\nAll outputs in: {out_dir}")


if __name__ == "__main__":
    main()
