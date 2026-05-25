"""
Step 9.2: Fine-tune CodeBERT (multi-class).

Số lớp (`num_labels`): mặc định đọc `metadata/num_classes.json` (sau `balance_and_report.py`);
fallback **OWASP 2025 (12 lớp)** nếu không có file. Tên lớp: `metadata/label_map.json` nếu có.
Dùng `--num_classes N` để ghi đè.

Tokenization:
  - Bài báo nêu **GLMF** (greedy longest-match-first); CodeBERT HF vẫn dùng **RoBERTa BPE**.
  - `--tokenization glmf` (mặc định): tiền xử lý GLMF (`glmf_tokenize.py`) rồi RobertaTokenizer —
    **xấp xỉ** paper; luận văn cần nêu không thay vocabulary BPE gốc.
  - `--tokenization raw`: chỉ tokenizer mặc định trên mã gốc.

Fine-tune (căn Hussain et al. — mục CodeBERT / experimental): batch **32**, lr **1e-3**,
tới **50** epoch, **early stopping** theo val macro F1 (`--patience`, mặc định 10).

Usage (Colab):
    !python train_codebert.py \
        --train  .../train.jsonl --val .../val.jsonl --test .../test.jsonl \
        --class_weights .../class_weights.json \
        --out .../runs/codebert

Local (Mac M4 ~16GB): thêm ``--preset local_m4``; ``num_labels`` đọc ``metadata/num_classes.json``.

Output:
    <out>/best_model/          (model + tokenizer checkpoint)
    <out>/metrics.json         (macro F1, per-class F1, confusion_matrix on test)
    <out>/confusion_matrix.png, confusion_matrix_normalized.png
    <out>/training_log.csv     (loss/f1 per epoch)
"""

import json
import argparse
import csv
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from transformers import (
    RobertaTokenizer,
    RobertaForSequenceClassification,
    get_linear_schedule_with_warmup,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

import glmf_tokenize

_CBP = Path(__file__).resolve().parent
_SRC = _CBP.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from class_config import (
    ClassConfig,
    DEFAULT_METADATA_DIR,
    add_class_config_args,
    class_config_from_args,
)
from codebert_max_length import FALLBACK_UNCONFIGURED, resolve_max_length  # noqa: E402
from eval.plot_confusion import save_branch_confusion_png  # noqa: E402

print("PYTHON:", sys.executable)
print("Torch:", torch.__version__)
print("MPS available:", torch.backends.mps.is_available())


def pick_training_device() -> torch.device:

    print("torch.cuda.is_available():", torch.cuda.is_available())

    has_mps_backend = getattr(torch.backends, "mps", None) is not None
    print("has_mps_backend:", has_mps_backend)

    if has_mps_backend:
        print("torch.backends.mps.is_available():", torch.backends.mps.is_available())
        print("torch.backends.mps.is_built():", torch.backends.mps.is_built())

    if torch.cuda.is_available():
        print("Using CUDA")
        return torch.device("cuda")

    if has_mps_backend and torch.backends.mps.is_available():
        print("Using Apple Silicon GPU (MPS)")
        return torch.device("mps")

    print("Falling back to CPU")
    return torch.device("cpu")


def autocast_if_amp(device: torch.device, enabled: bool):
    if not enabled:
        return nullcontext()
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=torch.float16)
    if device.type == "mps":
        return torch.autocast(device_type="mps", dtype=torch.float16)
    return nullcontext()


def make_grad_scaler(device: torch.device, use_amp: bool):
    if not use_amp or device.type not in ("cuda", "mps"):
        return None
    try:
        return torch.amp.GradScaler(device.type, enabled=True)
    except (TypeError, RuntimeError):
        return None


# ──────────────────────── Dataset ────────────────────────

class CodeDataset(Dataset):
    def __init__(
        self,
        jsonl_path: str,
        tokenizer,
        max_length: int,
        *,
        tokenization: str = "glmf",
        cache_encodings: bool = False,
    ):
        self.samples = []
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                self.samples.append(obj)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.tokenization = tokenization
        self._cached_rows = None
        if cache_encodings:
            path_name = Path(jsonl_path).name
            n = len(self.samples)
            print(
                f"cache_encodings: tokenizing {n} rows «{path_name}» on CPU "
                f"(GLMF+BPE) — large train sets can take many minutes; not frozen."
            )
            t0 = time.perf_counter()
            self._cached_rows = []
            try:
                from tqdm import tqdm

                sample_iter = tqdm(
                    self.samples,
                    desc=f"cache {path_name}",
                    unit="sample",
                )
                use_tqdm = True
            except ImportError:
                sample_iter = self.samples
                use_tqdm = False
            for i, s in enumerate(sample_iter):
                if not use_tqdm and i > 0 and i % 5000 == 0:
                    print(f"  ... cached {i}/{n}")
                text = glmf_tokenize.code_for_subword_tokenizer(s["text"], self.tokenization)
                enc = tokenizer(
                    text,
                    truncation=True,
                    padding="max_length",
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                self._cached_rows.append({
                    "input_ids": enc["input_ids"].squeeze(0).clone(),
                    "attention_mask": enc["attention_mask"].squeeze(0).clone(),
                    "label": torch.tensor(s["label"], dtype=torch.long),
                })
            elapsed = time.perf_counter() - t0
            print(f"cache_encodings: done «{path_name}» — {n} samples in {elapsed:.1f}s")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        if self._cached_rows is not None:
            return self._cached_rows[idx]
        s = self.samples[idx]
        text = glmf_tokenize.code_for_subword_tokenizer(s["text"], self.tokenization)
        enc = self.tokenizer(
            text,
            truncation=True,
            padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label": torch.tensor(s["label"], dtype=torch.long),
        }


# ──────────────────────── Eval ────────────────────────

def evaluate(model, loader, device, loss_fn=None, *, use_amp: bool = False):
    model.eval()
    all_preds, all_labels, total_loss = [], [], 0.0

    with torch.no_grad():
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            with autocast_if_amp(device, use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

            if loss_fn is not None:
                loss = loss_fn(logits.float(), labels)
                total_loss += loss.item() * len(labels)

            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    n = len(all_labels)
    avg_loss = total_loss / n if loss_fn else 0.0
    acc = accuracy_score(all_labels, all_preds)
    prec_macro, rec_macro, f1_macro, _ = precision_recall_fscore_support(
        all_labels, all_preds, average="macro", zero_division=0
    )
    return {
        "loss": avg_loss,
        "accuracy": acc,
        "precision_macro": prec_macro,
        "recall_macro": rec_macro,
        "f1_macro": f1_macro,
        "preds": np.array(all_preds),
        "labels": np.array(all_labels),
    }


# ──────────────────────── Train ────────────────────────

def train(args, num_labels: int, id_to_class: dict[int, str]):
    device = pick_training_device()
    print(f"Device: {device}")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = RobertaTokenizer.from_pretrained(args.model_name)
    model = RobertaForSequenceClassification.from_pretrained(
        args.model_name, num_labels=num_labels
    ).to(device)
    print(
        "HF load note: MISSING classifier / UNEXPECTED pooler in reports is normal — "
        "sequence-classification head is randomly initialized for fine-tuning."
    )

    if args.cache_encodings:
        print(
            "Next: CPU tokenization pass for train → val → test (silent gaps = still working). "
            "Install tqdm (`pip install tqdm`) for a progress bar."
        )

    train_ds = CodeDataset(
        args.train,
        tokenizer,
        args.max_length,
        tokenization=args.tokenization,
        cache_encodings=args.cache_encodings,
    )
    val_ds = CodeDataset(
        args.val,
        tokenizer,
        args.max_length,
        tokenization=args.tokenization,
        cache_encodings=args.cache_encodings,
    )
    test_ds = CodeDataset(
        args.test,
        tokenizer,
        args.max_length,
        tokenization=args.tokenization,
        cache_encodings=args.cache_encodings,
    )

    pin = device.type == "cuda"
    dl_kw = dict(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    if args.num_workers > 0:
        dl_kw["persistent_workers"] = True

    train_loader = DataLoader(train_ds, shuffle=True, **dl_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **dl_kw)
    test_loader = DataLoader(test_ds, shuffle=False, **dl_kw)

    # Class weights for imbalanced data
    if args.class_weights:
        with open(args.class_weights, encoding="utf-8") as f:
            cw = json.load(f)
        missing = [i for i in range(num_labels) if str(i) not in cw]
        if missing:
            raise SystemExit(
                f"class_weights.json thiếu khóa cho label_id: {missing}. "
                f"Cần đủ 0..{num_labels - 1} (num_labels={num_labels})."
            )
        weights = torch.tensor([cw[str(i)] for i in range(num_labels)],
                               dtype=torch.float32).to(device)
        print(f"Using class weights from {args.class_weights}")
    else:
        weights = None

    loss_fn = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_f1 = 0.0
    patience_counter = 0
    log_rows = []

    print(f"Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    print(
        f"Epochs: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr} | "
        f"Patience: {args.patience} | Tokenization: {args.tokenization} | "
        f"cache_encodings: {args.cache_encodings} | num_workers: {args.num_workers} | "
        f"fp16: {args.fp16 and device.type in ('cuda', 'mps')}"
    )
    print(f"Steps/epoch (train): {len(train_loader)}")
    if not args.cache_encodings:
        print(
            ">>> Chưa --cache_encodings: mỗi step tokenize GLMF+BPE trên CPU → step rất chậm. "
            "Thêm --cache_encodings (trừ khi thiếu RAM — ví dụ Mac 16GB với train.jsonl rất lớn)."
        )
    print(f"Num labels: {num_labels}")
    print("-" * 60)

    use_amp = bool(args.fp16 and device.type in ("cuda", "mps"))
    scaler = make_grad_scaler(device, use_amp)
    if use_amp and scaler is None:
        print("Warning: --fp16 bật nhưng không tạo được GradScaler → train fp32 (hãy nâng PyTorch).")

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0

        for step, batch in enumerate(train_loader):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["label"].to(device)

            optimizer.zero_grad(set_to_none=True)
            with autocast_if_amp(device, use_amp):
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                loss = loss_fn(outputs.logits, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

            running_loss += loss.item()

            if (step + 1) % 100 == 0:
                print(f"  Epoch {epoch} step {step+1}/{len(train_loader)} loss={loss.item():.4f}")

        avg_train_loss = running_loss / len(train_loader)
        val_metrics = evaluate(model, val_loader, device, loss_fn, use_amp=use_amp)

        log_rows.append({
            "epoch": epoch,
            "train_loss": round(avg_train_loss, 4),
            "val_loss": round(val_metrics["loss"], 4),
            "val_acc": round(val_metrics["accuracy"], 4),
            "val_f1_macro": round(val_metrics["f1_macro"], 4),
        })

        print(
            f"Epoch {epoch}/{args.epochs} | "
            f"train_loss={avg_train_loss:.4f} | "
            f"val_loss={val_metrics['loss']:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1_macro={val_metrics['f1_macro']:.4f}"
        )

        if val_metrics["f1_macro"] > best_val_f1:
            best_val_f1 = val_metrics["f1_macro"]
            patience_counter = 0
            best_model_dir = out_dir / "best_model"
            best_model_dir.mkdir(exist_ok=True)
            model.save_pretrained(best_model_dir)
            tokenizer.save_pretrained(best_model_dir)
            glmf_tokenize.save_tokenization_config(
                best_model_dir / "tokenization_config.json",
                args.tokenization,
                extra={"max_length": args.max_length},
            )
            print(f"  -> Saved best model (val_f1_macro={best_val_f1:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                print(f"  Early stopping at epoch {epoch}")
                break

    # Save training log
    log_csv = out_dir / "training_log.csv"
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss", "val_acc", "val_f1_macro"])
        w.writeheader()
        for row in log_rows:
            w.writerow(row)

    # ── Final test evaluation ──
    print("\n" + "=" * 60)
    print("Loading best model for test evaluation...")
    best_model_dir = out_dir / "best_model"
    model = RobertaForSequenceClassification.from_pretrained(best_model_dir).to(device)
    test_metrics = evaluate(model, test_loader, device, loss_fn, use_amp=use_amp)

    # Per-class report
    target_names = [id_to_class[i] for i in range(num_labels)]
    report = classification_report(
        test_metrics["labels"], test_metrics["preds"],
        target_names=target_names, digits=4, zero_division=0,
    )
    print(f"\nTEST RESULTS (Macro F1):")
    print(f"  Accuracy:        {test_metrics['accuracy']:.4f}")
    print(f"  Precision_macro: {test_metrics['precision_macro']:.4f}")
    print(f"  Recall_macro:    {test_metrics['recall_macro']:.4f}")
    print(f"  F1_macro:        {test_metrics['f1_macro']:.4f}")
    print(f"\nPer-class report:\n{report}")

    # Confusion matrix
    cm = confusion_matrix(test_metrics["labels"], test_metrics["preds"])

    # Save metrics
    per_class = precision_recall_fscore_support(
        test_metrics["labels"], test_metrics["preds"],
        labels=list(range(num_labels)), zero_division=0,
    )
    per_class_dict = {}
    for i in range(num_labels):
        per_class_dict[id_to_class[i]] = {
            "precision": round(float(per_class[0][i]), 4),
            "recall": round(float(per_class[1][i]), 4),
            "f1": round(float(per_class[2][i]), 4),
            "support": int(per_class[3][i]),
        }

    metrics_out = {
        "test_accuracy": round(test_metrics["accuracy"], 4),
        "test_precision_macro": round(test_metrics["precision_macro"], 4),
        "test_recall_macro": round(test_metrics["recall_macro"], 4),
        "test_f1_macro": round(test_metrics["f1_macro"], 4),
        "best_val_f1_macro": round(best_val_f1, 4),
        "per_class": per_class_dict,
        "confusion_matrix": cm.tolist(),
        "hyperparams": {
            "tokenization": args.tokenization,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "epochs_cap": args.epochs,
            "patience": args.patience,
            "max_length": args.max_length,
            "optimizer": "AdamW",
            "model_name": args.model_name,
            "cache_encodings": args.cache_encodings,
            "num_workers": args.num_workers,
            "fp16_amp": bool(use_amp),
            "device": str(device),
            "num_labels": num_labels,
            "preset": getattr(args, "preset", "paper"),
        },
        "paper_note": (
            "Hussain et al.: GLMF tokenization; fine-tune CodeBERT batch 32, lr 1e-3, 50 epochs, early stopping. "
            "Đồ án: GLMF = tiền xử lý + RoBERTa BPE (xấp xỉ); AdamW + linear warmup là biến thể thực tế phổ biến."
        ),
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_out, f, indent=2, ensure_ascii=False)

    branch_cfg = ClassConfig(
        num_classes=num_labels,
        id_to_class=id_to_class,
        source="train_codebert",
    )
    save_branch_confusion_png(cm, out_dir, branch_cfg, "CodeBERT")

    print(f"\nMetrics saved: {metrics_path}")
    print(f"Training log:  {log_csv}")
    print(f"Best model:    {best_model_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--train", required=True)
    parser.add_argument("--val", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument(
        "--preset",
        choices=("paper", "local_m4"),
        default="paper",
        help=(
            "paper: batch/lr/epoch như mặc định bài. "
            "local_m4: Mac ~16GB unified — batch tối đa 8, fp16+MPS/CUDA, không cache encodings, "
            "epochs≤20, patience≤5 (ghi đè bằng --batch_size / --epochs / … sau --preset)."
        ),
    )
    parser.add_argument("--class_weights", default=None,
                        help="Path to class_weights.json")
    add_class_config_args(parser)
    parser.add_argument("--model_name", default="microsoft/codebert-base")
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help=(
            "Số token tối đa. Mặc định: đọc metadata/codebert_max_length.json "
            f"(sau survey_token_lengths); không có file → {FALLBACK_UNCONFIGURED} + cảnh báo."
        ),
    )
    parser.add_argument(
        "--tokenization",
        choices=("glmf", "raw"),
        default="glmf",
        help="glmf: GLMF tiền xử lý rồi RobertaTokenizer (xấp xỉ paper). raw: mã gốc.",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Theo bài (CodeBERT): 32. Giảm nếu VRAM nhỏ.",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Theo bài: 1e-3 cho CodeBERT.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Theo bài: 50 epoch (có early stopping).",
    )
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping trên val macro F1 (bài có early stopping; tăng/giảm để tune).",
    )
    parser.add_argument(
        "--cache_encodings",
        action="store_true",
        help=(
            "Tiền tính GLMF + tokenizer một lần (RAM ↑, epoch nhanh hơn nhiều). "
            "Khuyến nghị Colab khi train.jsonl lớn / tokenization glmf."
        ),
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="Số worker DataLoader (Colab Linux: thử 2–4; Windows thường để 0).",
    )
    parser.add_argument(
        "--fp16",
        action="store_true",
        help="Mixed precision (fp16) trên GPU: CUDA hoặc Apple MPS; không áp dụng CPU.",
    )
    args = parser.parse_args()

    if args.preset == "local_m4":
        if args.cache_encodings:
            print("local_m4: tắt --cache_encodings (tránh OOM với train lớn trên ~16GB unified).")
        args.batch_size = min(args.batch_size, 8)
        args.fp16 = True
        args.cache_encodings = False
        args.num_workers = 0
        args.epochs = min(args.epochs, 20)
        args.patience = min(args.patience, 5)
        print(
            f"Preset local_m4: batch_size={args.batch_size}, fp16=True, cache_encodings=False, "
            f"num_workers=0, epochs={args.epochs}, patience={args.patience} "
            "(Mac M-series ~16GB; thêm --batch_size 2 nếu vẫn OOM)."
        )

    meta_dir = Path(args.metadata_dir) if getattr(args, "metadata_dir", None) else DEFAULT_METADATA_DIR
    args.max_length, ml_src = resolve_max_length(args.max_length, metadata_dir=meta_dir)
    print(f"max_length={args.max_length} ({ml_src})")

    cfg = class_config_from_args(args)
    print(f"num_labels={cfg.num_classes} ({cfg.source})")
    train(args, cfg.num_classes, cfg.id_to_class)
