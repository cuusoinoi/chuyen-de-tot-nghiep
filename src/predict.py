"""
Step 11.4: Inference đầu cuối — phân loại lỗ hổng đa lớp cho mã Java (`num_classes` trong config.json).

Pipeline:
  1. CodeBERT → [CLS] 768-dim
  2. Graph → CPG → GCN + BiAffine (cạnh) → RFE + MLP → 128-dim
  3. Fusion (MLP mặc định, hoặc QCNN tùy chọn) → vector cố định (896-d) → softmax đa lớp

Cần thư mục gói từ bước 11.3: runs/final_model/

Usage (local):
    python src/predict.py --code_file "sample.java" --model_dir "runs/final_model" \\
        --cpg_json "path/to/cpg.json"
    python src/predict.py --mode codebert --code_file "sample.java" --model_dir "runs/final_model"
      → chỉ nhánh CodeBERT (giống metric bước 9.2), không qua graph/fusion.

Fusion cần CPG JSON từ Joern headless (cùng format `data/interim/cpg/<sample_id>.json`).
Tạo nhanh: `python scripts/joern/cpg_from_snippet.py --code_file ... --sample_id ...`
"""

import argparse
import json
import re
import sys
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from scipy import sparse
from transformers import RobertaTokenizer, RobertaForSequenceClassification

from torch_geometric.data import Data

_GP = Path(__file__).resolve().parent / "graph"
if str(_GP) not in sys.path:
    sys.path.insert(0, str(_GP))
_CBP = Path(__file__).resolve().parent / "codebert"
if str(_CBP) not in sys.path:
    sys.path.insert(0, str(_CBP))
_FUS = Path(__file__).resolve().parent / "fusion"
if str(_FUS) not in sys.path:
    sys.path.insert(0, str(_FUS))
import glmf_tokenize  # noqa: E402
import node2vec_embed  # noqa: E402
from gcn_model import build_gcn_model  # noqa: E402
from graph_data import build_pyg_from_cpg  # noqa: E402
from fusion_mlp import FusionMLP  # noqa: E402
from qcnn_classifier import FusionQCNN  # noqa: E402

# OWASP Top 10:2025 gợi ý cho báo cáo (preset owasp2025_a01_a05 — khớp HUONG_DAN.md)
CLASS_META: dict[str, dict] = {
    "safe": {"owasp": None, "cwe": []},
    "sql_injection": {"owasp": "A05_2025 Injection", "cwe": ["CWE-89"]},
    "xss": {"owasp": "A05_2025 Injection", "cwe": ["CWE-80"]},
    "command_injection": {"owasp": "A05_2025 Injection", "cwe": ["CWE-78"]},
    "xpath_injection": {"owasp": "A05_2025 Injection", "cwe": ["CWE-643"]},
    "http_splitting": {"owasp": "A05_2025 Injection", "cwe": ["CWE-113"]},
    "format_string": {"owasp": "A05_2025 Injection", "cwe": ["CWE-134"]},
    "external_config": {"owasp": "A02_2025 Security Misconfiguration", "cwe": ["CWE-15"]},
    "cwe_23": {"owasp": "A01_2025 Broken Access Control", "cwe": ["CWE-23"]},
    "cwe_36": {"owasp": "A01_2025 Broken Access Control", "cwe": ["CWE-36"]},
    "cwe_129": {"owasp": "A05_2025 Injection", "cwe": ["CWE-129"]},
    "cwe_470": {"owasp": "A05_2025 Injection", "cwe": ["CWE-470"]},
    # legacy_14 (nếu dùng checkpoint cũ)
    "ldap_injection": {"owasp": "A05_2025 Injection", "cwe": ["CWE-90"]},
    "open_redirect": {"owasp": "A01_2025 Broken Access Control", "cwe": ["CWE-601"]},
    "weak_crypto": {"owasp": "A04_2025 Cryptographic Failures", "cwe": ["CWE-327"]},
    "hardcoded_cred": {"owasp": "A04_2025 Cryptographic Failures", "cwe": ["CWE-798"]},
    "cleartext_transmission": {"owasp": "A04_2025 Cryptographic Failures", "cwe": ["CWE-319"]},
    "malicious_code": {"owasp": "A03_2025 Supply Chain", "cwe": ["CWE-506"]},
}

# ── Model definitions (must match training) ──────────────────────────
# GCNClassifier: src/graph/gcn_model.py (GCN + BiAffine trên cạnh)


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


def normalize_fusion_vec(x: np.ndarray, target_dim: int) -> np.ndarray:
    """Khớp build_fusion_dataset: pad phải 0 hoặc cắt đầu về target_dim."""
    x = x.astype(np.float32, copy=False)
    d = x.shape[0]
    if d == target_dim:
        return x
    if d > target_dim:
        return x[:target_dim]
    o = np.zeros(target_dim, dtype=np.float32)
    o[:d] = x
    return o


def build_fusion_head(fusion_cfg: dict, num_classes: int, device: torch.device):
    """MLP (mặc định) hoặc QCNN — khớp train_fusion.py --head."""
    head = fusion_cfg.get("head") or "mlp"
    payload = {**fusion_cfg, "num_classes": num_classes, "n_classes": num_classes}
    if head == "mlp":
        return FusionMLP.from_hparams(payload).to(device)
    if head == "qcnn":
        return FusionQCNN.from_hparams(payload).to(device)
    raise ValueError(f"Unsupported fusion head {head!r}; use mlp or qcnn.")


# ── CPG: chỉ từ file JSON (Joern pipeline) ────────────────────────────

def sanitize_code(code: str) -> str:
    return re.sub(r"^package\s*;", "// package removed", code, count=1, flags=re.MULTILINE)


def prepare_inference_code(code: str) -> str:
    code = sanitize_code(code)
    return code if code.strip() else "// (empty)"


def load_cpg_json(path: Path) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


# ── Node features → PyG Data ─────────────────────────────────────────

def cpg_to_pyg(cpg: dict, models: dict, device: torch.device) -> Data:
    # models["gcn"] là nn.Module; hyperparams nằm trong config.json
    gcn_cfg = models["config"].get("gcn", {})
    node_features = gcn_cfg.get("node_features", "types")
    emb_dir = models.get("emb_dir")
    n2v_override = None
    if node_features in ("node2vec", "concat", "learned_concat"):
        nv = models.get("node2vec") or node2vec_embed.default_node2vec_params()
        n2v_kw = {k: nv[k] for k in (
            "dimensions", "walk_length", "num_walks", "p", "q",
            "window", "negative", "workers", "batch_words", "seed",
        ) if k in nv}
        n2v_override = node2vec_embed.embed_cpg_nodes(cpg, quiet=True, **n2v_kw)
    data = build_pyg_from_cpg(
        cpg,
        label=0,
        type_vocab=models["type_vocab"],
        projection=models["projection"],
        emb_dir=emb_dir,
        sample_id="_predict",
        node_features=node_features,
        n2v_override=n2v_override,
    )
    if data is None:
        raise ValueError("CPG quá nhỏ hoặc thiếu node2vec (learned_concat).")
    data.batch = torch.zeros(data.num_nodes, dtype=torch.long)
    return data.to(device)


# ── Main inference ────────────────────────────────────────────────────

def load_models(model_dir: Path, device: torch.device, mode: str = "fusion"):
    with open(model_dir / "config.json", encoding="utf-8") as f:
        config = json.load(f)

    codebert_path = model_dir / "codebert"
    tokenizer = RobertaTokenizer.from_pretrained(str(codebert_path))
    seq_cls = RobertaForSequenceClassification.from_pretrained(str(codebert_path)).to(
        device
    ).eval()

    out = {
        "config": config,
        "tokenizer": tokenizer,
        "seq_classifier": seq_cls,
    }

    tc_path = codebert_path / "tokenization_config.json"
    if tc_path.exists():
        with open(tc_path, encoding="utf-8") as f:
            out["codebert_tokenization"] = json.load(f).get("tokenization", "glmf")
    else:
        out["codebert_tokenization"] = config.get("codebert", {}).get("tokenization", "glmf")

    if mode == "codebert":
        return out

    # Fusion: encoder riêng + graph + FusionQCNN
    out["codebert"] = seq_cls.roberta
    nc = int(config.get("num_classes", len(config.get("label_map", {})) or 12))
    with open(model_dir / "type_vocab.json", encoding="utf-8") as f:
        type_vocab = json.load(f)
    projection = np.load(model_dir / "projection_matrix.npy")
    gcn_cfg = config["gcn"]
    arch = gcn_cfg.get("arch", "standard")
    gcn = build_gcn_model(
        arch,
        num_classes=nc,
        num_node_types=int(gcn_cfg.get("num_node_types", len(type_vocab))),
        type_embed_dim=int(gcn_cfg.get("type_embed_dim", 96)),
        n2v_dim=int(gcn_cfg.get("n2v_dim", 0)),
        in_dim=int(gcn_cfg.get("in_dim", 64)),
        hidden_dim=int(gcn_cfg["hidden_dim"]),
        num_layers=int(gcn_cfg["num_layers"]),
        dropout=float(gcn_cfg["dropout"]),
        biaff_dim=int(gcn_cfg.get("biaff_dim", 64)),
    ).to(device)
    gcn.load_state_dict(torch.load(model_dir / "gcn_model.pt", map_location=device, weights_only=True))
    gcn.eval()

    rfemlp_cfg = config["rfemlp"]
    rfemlp = RFEMLP(
        in_dim=rfemlp_cfg["in_dim"], hidden_dim=rfemlp_cfg["hidden_dim"], num_classes=nc,
    ).to(device)
    rfemlp.load_state_dict(torch.load(model_dir / "rfemlp_model.pt", map_location=device, weights_only=True))
    rfemlp.eval()

    fusion_cfg = config["fusion"]
    fusion = build_fusion_head(fusion_cfg, nc, device)
    fusion.load_state_dict(torch.load(model_dir / "fusion_model.pt", map_location=device, weights_only=True))
    fusion.eval()

    nv_path = model_dir / "node2vec_config.json"
    node2vec_cfg = (
        node2vec_embed.load_node2vec_config(nv_path)
        if nv_path.exists()
        else node2vec_embed.default_node2vec_params()
    )
    rfe_mask = np.load(model_dir / "rfe_mask.npy")
    scaler_data = np.load(model_dir / "scaler_params.npz")
    scaler_mean = scaler_data["mean"]
    scaler_scale = scaler_data["scale"]

    fusion_zpath = model_dir / "fusion_zscore.npz"
    fusion_zscore = None
    if fusion_zpath.exists():
        fz = np.load(fusion_zpath)
        fusion_zscore = {
            "mean": fz["mean"].astype(np.float32),
            "scale": np.clip(fz["scale"].astype(np.float32), 1e-10, None),
        }

    out.update(
        {
            "gcn": gcn,
            "rfemlp": rfemlp,
            "fusion": fusion,
            "type_vocab": type_vocab,
            "projection": projection,
            "node2vec": node2vec_cfg,
            "rfe_mask": rfe_mask,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "fusion_zscore": fusion_zscore,
        }
    )
    return out


def _format_output(config: dict, probs: np.ndarray, inference_mode: str) -> dict:
    pred_label = int(probs.argmax())
    max_p = float(probs[pred_label])
    label_map = config.get("label_map", {})

    if max_p >= 0.8:
        confidence = "high"
    elif max_p >= 0.5:
        confidence = "medium"
    elif max_p >= 0.25:
        confidence = "low"
    else:
        confidence = "very_low"

    pred_name = label_map.get(str(pred_label), str(pred_label))
    prob_dict = {
        label_map.get(str(i), str(i)): round(float(probs[i]), 4)
        for i in range(len(probs))
    }

    meta = CLASS_META.get(pred_name, {"owasp": None, "cwe": []})

    return {
        "inference_mode": inference_mode,
        "prediction": pred_name,
        "owasp": meta["owasp"],
        "cwe": meta["cwe"],
        "confidence": confidence,
        "probabilities": prob_dict,
        "top_probability": round(max_p, 4),
    }


def _encode_codebert_inputs(
    code: str, models: dict, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    config = models["config"]
    max_length = config["codebert"]["max_length"]
    code = prepare_inference_code(code)
    tok_mode = models.get("codebert_tokenization", "glmf")
    code_tok = glmf_tokenize.code_for_subword_tokenizer(code, tok_mode)
    enc = models["tokenizer"](
        code_tok,
        truncation=True,
        padding="max_length",
        max_length=max_length,
        return_tensors="pt",
    )
    return enc["input_ids"].to(device), enc["attention_mask"].to(device)


def _graph_rfemlp_input(
    cpg: dict, models: dict, device: torch.device
) -> tuple[torch.Tensor, int, np.ndarray]:
    """GCN → RFE → scaler → tensor đầu vào RFEMLP (1 × in_dim)."""
    nodes = cpg.get("nodes") or []
    num_nodes = len(nodes)
    out_dim = int(models["rfemlp"].feature_layer[0].out_features)
    if num_nodes < 2:
        scaled = np.zeros(models["rfemlp"].net[0].in_features, dtype=np.float32)
        t = torch.tensor(scaled, dtype=torch.float32).unsqueeze(0).to(device)
        return t, num_nodes, np.zeros(out_dim, dtype=np.float32)

    pyg_data = cpg_to_pyg(cpg, models, device)
    with torch.no_grad():
        _, graph_emb = models["gcn"](pyg_data)
    gcn_feat = graph_emb.cpu().numpy().flatten()
    gcn_rfe = gcn_feat[models["rfe_mask"]]
    gcn_scaled = (gcn_rfe - models["scaler_mean"]) / np.clip(
        models["scaler_scale"], 1e-10, None
    )
    t = torch.tensor(gcn_scaled, dtype=torch.float32).unsqueeze(0).to(device)
    with torch.no_grad():
        graph_feat = models["rfemlp"].extract_features(t).cpu().numpy().flatten()
    return t, num_nodes, graph_feat


def predict(
    code: str,
    models: dict,
    device: torch.device,
    mode: str = "fusion",
    debug: bool = False,
    cpg: dict | None = None,
) -> dict:
    config = models["config"]
    input_ids, attention_mask = _encode_codebert_inputs(code, models, device)

    if mode == "codebert":
        with torch.no_grad():
            logits = models["seq_classifier"](
                input_ids=input_ids, attention_mask=attention_mask
            ).logits
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()
        out = _format_output(config, probs, "codebert")
        if debug:
            out["debug"] = {"note": "codebert-only — không có graph"}
        return out

    if mode == "graph":
        if cpg is None:
            raise ValueError("graph mode cần tham số cpg (dict) — từ file JSON Joern.")
        rfemlp_input, num_nodes, graph_feat = _graph_rfemlp_input(cpg, models, device)
        with torch.no_grad():
            logits = models["rfemlp"](rfemlp_input)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()
        out = _format_output(config, probs, "gcn_rfemlp")
        if debug:
            out["debug"] = {
                "cpg_num_nodes": num_nodes,
                "graph_branch_is_all_zeros": bool(np.allclose(graph_feat, 0.0)),
                "graph_embedding_L2": round(float(np.linalg.norm(graph_feat)), 4),
            }
        return out

    # ── Branch 1: CodeBERT encoder → 768-dim [CLS] ──
    with torch.no_grad():
        out = models["codebert"](
            input_ids=input_ids, attention_mask=attention_mask,
        )
    seq_feat = out.last_hidden_state[:, 0, :].cpu().numpy().flatten()

    # ── Branch 2: Graph → 128-dim (CPG từ Joern JSON) ──
    if cpg is None:
        raise ValueError("Fusion mode cần tham số cpg (dict) — từ file JSON Joern.")
    rfemlp_input, num_nodes, graph_feat = _graph_rfemlp_input(cpg, models, device)

    # ── Fusion → prediction (Z-score vector nối nếu có fusion_zscore.npz) ──
    fused = np.concatenate([seq_feat, graph_feat]).astype(np.float32)
    fdim = int(models["config"]["fusion"].get("input_dim", fused.shape[0]))
    fused = normalize_fusion_vec(fused, fdim)
    z = models.get("fusion_zscore")
    if z is not None:
        fused = (fused - z["mean"]) / z["scale"]
    fused_tensor = torch.tensor(fused).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = models["fusion"](fused_tensor)
        probs = torch.softmax(logits, dim=1).cpu().numpy().flatten()

    out = _format_output(config, probs, "fusion")
    if debug:
        seq_norm = float(np.linalg.norm(seq_feat))
        graph_norm = float(np.linalg.norm(graph_feat))
        out["debug"] = {
            "cpg_built": cpg is not None,
            "cpg_num_nodes": num_nodes,
            "graph_branch_is_all_zeros": bool(np.allclose(graph_feat, 0.0)),
            "seq_embedding_L2": round(seq_norm, 4),
            "graph_embedding_L2": round(graph_norm, 4),
        }
    return out


def main():
    parser = argparse.ArgumentParser(description="Multi-class Java vulnerability prediction")
    parser.add_argument("--code_file", help="Path to a .java file")
    parser.add_argument("--code_text", help="Inline Java code string")
    parser.add_argument("--model_dir", required=True, help="Path to runs/final_model/")
    parser.add_argument(
        "--mode",
        choices=("fusion", "codebert", "graph"),
        default="fusion",
        help="fusion | codebert | graph (GCN→RFEMLP). graph/fusion cần --cpg_json.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Thêm khối debug (CPG, norm vector nhánh seq/graph, có fallback vector 0 không).",
    )
    parser.add_argument(
        "--cpg_json",
        help="Bắt buộc với --mode fusion: file CPG JSON (output convert Joern).",
    )
    args = parser.parse_args()

    if not args.code_file and not args.code_text:
        parser.error("Provide either --code_file or --code_text")

    if args.mode in ("fusion", "graph") and not args.cpg_json:
        parser.error(f"--mode {args.mode} requires --cpg_json (Joern CPG JSON)")

    if args.code_file:
        code = Path(args.code_file).read_text(encoding="utf-8", errors="ignore")
        source = args.code_file
    else:
        code = args.code_text
        source = "<inline>"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = Path(args.model_dir)

    print(f"Loading models from {model_dir} (mode={args.mode}) ...")
    models = load_models(model_dir, device, mode=args.mode)
    print(f"Device: {device}")
    print(f"Analyzing: {source}")
    print(f"Code length: {len(code)} chars")
    print("-" * 50)

    cpg_dict = None
    if args.mode == "fusion":
        cpg_dict = load_cpg_json(Path(args.cpg_json))
        if cpg_dict is None:
            parser.error(f"Cannot read CPG JSON: {args.cpg_json}")

    result = predict(
        code,
        models,
        device,
        mode=args.mode,
        debug=args.debug,
        cpg=cpg_dict,
    )

    print(json.dumps(result, indent=2, ensure_ascii=False))

    pred = result["prediction"]
    print(f"\nPredicted class: {pred} (confidence tier: {result['confidence']})")


if __name__ == "__main__":
    main()
