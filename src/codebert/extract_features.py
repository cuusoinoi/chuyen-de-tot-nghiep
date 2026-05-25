"""
Step 9.3: Trích vector chuỗi 768 chiều từ CodeBERT fine-tuned (RoBERTa: token đầu `<s>` / vị trí 0).

Dùng cho fusion: nối [768 | 128] trước MLP fusion (tương đương nhánh sequence trước QCNN trong bài).

**Tokenization:** phải khớp lúc train (`best_model/tokenization_config.json` nếu có; không thì `--tokenization`).

Usage (Colab - chạy SAU khi 9.2 train xong):
    !python extract_features.py \
        --model_dir /content/drive/MyDrive/do_an/runs/codebert/best_model \
        --data_dir  /content/drive/MyDrive/do_an/codebert \
        --out_dir   /content/drive/MyDrive/do_an/features_seq

Input:  runs/codebert/best_model/  (fine-tuned model từ 9.2)
        data/processed/codebert/train.jsonl, val.jsonl, test.jsonl
Output: features_seq/all_features.npz (768-dim vector per sample)
"""

import json
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification

import glmf_tokenize

_CBP = Path(__file__).resolve().parent
_SRC = _CBP.parent
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))
from class_config import DEFAULT_METADATA_DIR  # noqa: E402
from codebert_max_length import metrics_path_for_model_dir, resolve_max_length  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Extract CodeBERT [CLS] features")
    parser.add_argument("--model_dir", required=True,
                        help="Path to fine-tuned CodeBERT best_model/ folder")
    parser.add_argument("--data_dir", required=True,
                        help="Path to folder with train.jsonl, val.jsonl, test.jsonl")
    parser.add_argument("--out_dir", required=True,
                        help="Output folder for feature files")
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help="Mặc định: hyperparams.max_length từ runs/.../metrics.json hoặc metadata/codebert_max_length.json.",
    )
    parser.add_argument(
        "--metadata_dir",
        default=None,
        help=f"Thư mục metadata (mặc định: {DEFAULT_METADATA_DIR}).",
    )
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument(
        "--tokenization",
        choices=("glmf", "raw"),
        default="glmf",
        help="Chỉ dùng nếu thiếu tokenization_config.json trong model_dir; nên khớp train.",
    )
    args = parser.parse_args()

    meta_dir = Path(args.metadata_dir) if args.metadata_dir else DEFAULT_METADATA_DIR
    metrics_path = metrics_path_for_model_dir(Path(args.model_dir))
    args.max_length, ml_src = resolve_max_length(
        args.max_length,
        metadata_dir=meta_dir,
        metrics_path=metrics_path,
    )
    print(f"max_length={args.max_length} ({ml_src})")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    model_dir = Path(args.model_dir)
    tokenizer = RobertaTokenizer.from_pretrained(args.model_dir)
    full_model = RobertaForSequenceClassification.from_pretrained(args.model_dir)
    model = full_model.roberta.to(device)
    model.eval()

    tc_path = model_dir / "tokenization_config.json"
    if tc_path.exists():
        with open(tc_path, encoding="utf-8") as f:
            tokenization = json.load(f).get("tokenization", args.tokenization)
        print(f"Tokenization from checkpoint: {tokenization}")
    else:
        tokenization = args.tokenization
        print(f"Tokenization (CLI): {tokenization}")

    all_samples = []
    for split_name in ["train", "val", "test"]:
        jsonl_path = Path(args.data_dir) / f"{split_name}.jsonl"
        if not jsonl_path.exists():
            print(f"Warning: {jsonl_path} not found, skipping")
            continue
        with open(jsonl_path, encoding="utf-8") as f:
            for line in f:
                obj = json.loads(line)
                all_samples.append(obj)

    print(f"Total samples to extract: {len(all_samples)}")

    all_ids = []
    all_features = []

    with torch.no_grad():
        for start in range(0, len(all_samples), args.batch_size):
            batch = all_samples[start : start + args.batch_size]
            texts = [
                glmf_tokenize.code_for_subword_tokenizer(s["text"], tokenization)
                for s in batch
            ]
            ids = [s["sample_id"] for s in batch]

            enc = tokenizer(
                texts,
                truncation=True,
                padding="max_length",
                max_length=args.max_length,
                return_tensors="pt",
            )
            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)

            outputs = model(input_ids=input_ids, attention_mask=attention_mask)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()

            for i, sid in enumerate(ids):
                all_ids.append(sid)
                all_features.append(cls_embeddings[i])

            processed = start + len(batch)
            if (start // args.batch_size + 1) % 20 == 0:
                print(f"  Extracted {processed}/{len(all_samples)} ...")

    feature_matrix = np.stack(all_features)
    np.savez(
        out_dir / "all_features.npz",
        sample_ids=np.array(all_ids),
        features=feature_matrix,
    )

    print(f"\nDone! Extracted {len(all_ids)} feature vectors")
    print(f"Feature shape: {feature_matrix.shape}")
    print(f"Output: {out_dir / 'all_features.npz'}")


if __name__ == "__main__":
    main()
