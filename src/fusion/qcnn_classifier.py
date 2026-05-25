"""
Fusion QCNN + self-attentive pooling (tinh thần Hussain et al., Sci Rep 2024).

Kiến trúc thực tế (bài không công khai code đầy đủ):
  1. Chiếu vector cổ điển đã nối (CodeBERT + graph, thường 896-d sau Z-score) → góc RY cho **basis/angle encoding**
     (PennyLane `AngleEmbedding`, rotation='Y') trên **n_qubit** (mặc định 4 như bài).
  2. **RQC**: `StronglyEntanglingLayers` (lặp lại tương đương random quantum circuit có trainable parameters).
  3. Đo **Pauli-Z** mỗi qubit → vector cổ điển; **gộp với nhánh cổ điển** tạo chuỗi token (1 token lượng tử + N-1 token chiếu từ vector đầu vào).
  4. **Multi-head self-attention** (PyTorch) + residual + FFN nhẹ → mean pooling → logits đa lớp.

Giới hạn: mô phỏng `default.qubit` chậm — giảm `n_qlayers`, `batch_size`, hoặc `n_qubits` (ghi trong luận văn).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import pennylane as qml
except ImportError as e:  # pragma: no cover
    qml = None
    _PL_ERR = e
else:
    _PL_ERR = None


def _require_pennylane():
    if qml is None:
        raise ImportError(
            "Cần cài PennyLane: pip install pennylane  (xem requirements-qcnn.txt)"
        ) from _PL_ERR


class FusionQCNN(nn.Module):
    """
    QCNN đầu fusion: AngleEmbedding (RY) + StronglyEntanglingLayers + đo Z
    → token hóa + MultiheadAttention → classifier.
    """

    def __init__(
        self,
        input_dim: int = 896,
        n_qubits: int = 4,
        n_qlayers: int = 2,
        seq_len: int = 8,
        d_model: int = 64,
        n_heads: int = 4,
        n_classes: int = 12,
        attn_dropout: float = 0.1,
        classical_slots: int | None = None,
    ):
        super().__init__()
        _require_pennylane()
        if n_heads <= 0 or d_model % n_heads != 0:
            raise ValueError("d_model phải chia hết cho n_heads")
        if n_qubits < 2:
            raise ValueError("Cần ít nhất 2 qubit cho entangling")

        self.input_dim = input_dim
        self.n_qubits = n_qubits
        self.n_qlayers = n_qlayers
        self.seq_len = seq_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_classes = n_classes

        if classical_slots is None:
            classical_slots = seq_len - 1
        self.classical_slots = classical_slots
        if classical_slots + 1 != seq_len:
            raise ValueError("seq_len phải bằng classical_slots + 1 (token lượng tử)")

        # Góc encoding: từ input → n_qubits (sau tanh × π)
        self.enc_mlp = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Linear(256, n_qubits),
        )

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def _circuit(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits), rotation="Y")
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        weight_shapes = {"weights": (n_qlayers, n_qubits, 3)}
        self.qlayer = qml.qnn.TorchLayer(_circuit, weight_shapes)

        self.q_to_model = nn.Linear(n_qubits, d_model)

        # Token cổ điển: chiếu input → (classical_slots * d_model) — “spatial channel” trước attention
        self.class_token_mlp = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, classical_slots * d_model),
        )

        self.mha = nn.MultiheadAttention(
            d_model, n_heads, dropout=attn_dropout, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(attn_dropout),
            nn.Linear(d_model * 2, d_model),
        )
        self.norm2 = nn.LayerNorm(d_model)
        self.classifier = nn.Linear(d_model, n_classes)
        # TorchLayer + default.qubit: mô phỏng CPU; không đưa qlayer lên CUDA (tránh device mismatch).
        self.qlayer.cpu()

    def to(self, *args, **kwargs):
        """Classical submodules theo device; ``qlayer`` luôn CPU (PennyLane simulator)."""
        super().to(*args, **kwargs)
        self.qlayer.cpu()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (batch, input_dim)
        return: logits (batch, n_classes)
        """
        bsz = x.size(0)
        angles = torch.pi * torch.tanh(self.enc_mlp(x))
        # default.qubit chạy CPU; đầu vào/weights qlayer phải CPU, output đưa lại device của x.
        q_z = self.qlayer(angles.cpu().float())
        if isinstance(q_z, (list, tuple)):
            q_z = torch.stack(q_z, dim=-1)
        if q_z.dim() == 1:
            q_z = q_z.unsqueeze(0)
        q_z = q_z.to(device=x.device, dtype=x.dtype)
        q_tok = self.q_to_model(q_z).unsqueeze(1)

        ct = self.class_token_mlp(x).view(bsz, self.classical_slots, self.d_model)
        tokens = torch.cat([q_tok, ct], dim=1)

        attn_out, _ = self.mha(tokens, tokens, tokens, need_weights=False)
        h = self.norm1(tokens + attn_out)
        h2 = self.ff(h)
        h = self.norm2(h + h2)
        pooled = h.mean(dim=1)
        return self.classifier(pooled)

    def to_hparams(self) -> dict[str, Any]:
        return {
            "head": "qcnn",
            "input_dim": self.input_dim,
            "n_qubits": self.n_qubits,
            "n_qlayers": self.n_qlayers,
            "seq_len": self.seq_len,
            "d_model": self.d_model,
            "n_heads": self.n_heads,
            "n_classes": self.n_classes,
            "classical_slots": self.classical_slots,
            "pennylane_device": "default.qubit",
            "encoding": "AngleEmbedding-Y + StronglyEntanglingLayers",
            "readout": "PauliZ expectations",
        }

    @classmethod
    def from_hparams(cls, d: dict[str, Any]) -> "FusionQCNN":
        return cls(
            input_dim=int(d.get("input_dim", 896)),
            n_qubits=int(d.get("n_qubits", 4)),
            n_qlayers=int(d.get("n_qlayers", 2)),
            seq_len=int(d.get("seq_len", 8)),
            d_model=int(d.get("d_model", 64)),
            n_heads=int(d.get("n_heads", 4)),
            n_classes=int(d.get("n_classes", 12)),
            attn_dropout=float(d.get("attn_dropout", 0.1)),
            classical_slots=d.get("classical_slots"),
        )


def save_qcnn_hparams(path: Path, h: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(h, f, indent=2, ensure_ascii=False)
