"""
GCN + khối BiAffine trên cặp nút láng giềng (bám tinh thần dependency / bài Hussain et al.).

Sau các lớp GCNConv, với mỗi cạnh có hướng (src → dst) tính tương tác song tuyến:
  e_{ij} = ReLU( U h_i ⊙ V h_j )
rồi gộp theo đồ thị (mean theo batch cạnh). Vector đồ thị cuối:
  graph_emb = ReLU( W_fuse [ mean_nodes(h) || mean_edges(e) ] )
vẫn có kích thước `hidden_dim` để RFEMLP / fusion giữ nguyên luồng 128-dim.

Lưu ý: Kiến trúc PyG cụ thể không được paper mô tả chi tiết; đây là thiết kế có forward rõ ràng,
tương đương “bilinear trên cặp láng giềng rồi gộp” rồi nối với pooling nút chuẩn.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, global_mean_pool

from cpg_relations import NUM_RELATIONS


def _scatter_mean_edges(
    edge_feat: torch.Tensor,
    edge_batch: torch.Tensor,
    dim_size: int,
) -> torch.Tensor:
    """Mean theo chỉ số đồ thị cho mỗi cạnh; đồ thị không có cạnh → hàng 0 (không dùng torch_scatter)."""
    if edge_feat.size(0) == 0:
        return edge_feat.new_zeros(dim_size, edge_feat.size(1))

    d = edge_feat.size(1)
    out = torch.zeros(dim_size, d, device=edge_feat.device, dtype=edge_feat.dtype)
    cnt = torch.zeros(dim_size, device=edge_feat.device, dtype=edge_feat.dtype)
    out.index_add_(0, edge_batch, edge_feat)
    cnt.index_add_(
        0,
        edge_batch,
        torch.ones(edge_batch.size(0), device=edge_feat.device, dtype=edge_feat.dtype),
    )
    cnt_safe = cnt.clamp(min=1.0)
    out = out / cnt_safe.unsqueeze(1)
    return out * (cnt > 0).unsqueeze(1).to(edge_feat.dtype)


class GCNClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        num_classes: int = 12,
        num_layers: int = 2,
        dropout: float = 0.3,
        biaff_dim: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.biaff_dim = biaff_dim
        self.dropout = dropout

        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(in_dim, hidden_dim))
        for _ in range(num_layers - 1):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

        # BiAffine trên cạnh: hai chiếu tuyến tính rồi tích từng phần tử (tương đương một lớp bilinear đường chéo).
        self.U = nn.Linear(hidden_dim, biaff_dim, bias=False)
        self.V = nn.Linear(hidden_dim, biaff_dim, bias=False)
        self.graph_fuse = nn.Linear(hidden_dim + biaff_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        node_pool = global_mean_pool(x, batch)
        B = int(batch.max().item()) + 1

        if edge_index.numel() == 0:
            edge_pool = x.new_zeros(B, self.biaff_dim)
        else:
            src, dst = edge_index
            hi = self.U(x)
            hj = self.V(x)
            edge_feat = F.relu(hi[src] * hj[dst])
            edge_batch = batch[src]
            edge_pool = _scatter_mean_edges(edge_feat, edge_batch, B)

        fused = torch.cat([node_pool, edge_pool], dim=-1)
        graph_emb = F.relu(self.graph_fuse(fused))
        graph_emb = F.dropout(graph_emb, p=self.dropout, training=self.training)
        out = self.classifier(graph_emb)
        return out, graph_emb


class JoernRGCNClassifier(nn.Module):
    """
    GCN đa quan hệ (AST / CFG / DDG / CDG) + embedding loại nút Joern (học được).
    Tận dụng CPG14 — khác tree-sitter chỉ gộp cạnh một tầng.
    """

    def __init__(
        self,
        num_node_types: int,
        type_embed_dim: int = 96,
        n2v_dim: int = 0,
        hidden_dim: int = 128,
        num_classes: int = 12,
        num_layers: int = 2,
        num_relations: int = NUM_RELATIONS,
        dropout: float = 0.3,
        biaff_dim: int = 64,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.biaff_dim = biaff_dim
        self.dropout = dropout
        self.n2v_dim = n2v_dim
        self.num_relations = num_relations

        self.type_emb = nn.Embedding(num_node_types, type_embed_dim, padding_idx=0)
        in_dim = type_embed_dim + n2v_dim
        self.input_proj = nn.Linear(in_dim, hidden_dim) if in_dim != hidden_dim else nn.Identity()

        self.rel_layers = nn.ModuleList()
        self.rel_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.rel_layers.append(
                nn.ModuleList([GCNConv(hidden_dim, hidden_dim) for _ in range(num_relations)])
            )
            self.rel_norms.append(nn.LayerNorm(hidden_dim))

        self.rel_U = nn.ModuleList(
            [nn.Linear(hidden_dim, biaff_dim, bias=False) for _ in range(num_relations)]
        )
        self.rel_V = nn.ModuleList(
            [nn.Linear(hidden_dim, biaff_dim, bias=False) for _ in range(num_relations)]
        )
        self.graph_fuse = nn.Linear(hidden_dim + biaff_dim, hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def _rel_gcn(self, x, edge_index, edge_type, layer_convs):
        agg = None
        used = 0
        for r, conv in enumerate(layer_convs):
            mask = edge_type == r
            if mask.sum() == 0:
                continue
            h_r = conv(x, edge_index[:, mask])
            agg = h_r if agg is None else agg + h_r
            used += 1
        if used == 0:
            return x
        return agg / used

    def _node_inputs(self, data):
        h = self.type_emb(data.node_type)
        if self.n2v_dim > 0 and data.x is not None and data.x.size(1) == self.n2v_dim:
            h = torch.cat([h, data.x], dim=-1)
        return self.input_proj(h)

    def forward(self, data):
        x = self._node_inputs(data)
        edge_index, edge_type, batch = data.edge_index, data.edge_type, data.batch

        for layer_convs, norm in zip(self.rel_layers, self.rel_norms, strict=True):
            x = self._rel_gcn(x, edge_index, edge_type, layer_convs)
            x = norm(F.relu(x))
            x = F.dropout(x, p=self.dropout, training=self.training)

        node_pool = global_mean_pool(x, batch)
        B = int(batch.max().item()) + 1

        if edge_index.numel() == 0:
            edge_pool = x.new_zeros(B, self.biaff_dim)
        else:
            src, dst = edge_index
            eb_list, ef_list = [], []
            for r in range(self.num_relations):
                mask = edge_type == r
                if mask.sum() == 0:
                    continue
                hi = self.rel_U[r](x)
                hj = self.rel_V[r](x)
                ef_list.append(F.relu(hi[src[mask]] * hj[dst[mask]]))
                eb_list.append(batch[src[mask]])
            if ef_list:
                edge_feat = torch.cat(ef_list, dim=0)
                edge_batch = torch.cat(eb_list, dim=0)
                edge_pool = _scatter_mean_edges(edge_feat, edge_batch, B)
            else:
                edge_pool = x.new_zeros(B, self.biaff_dim)

        fused = torch.cat([node_pool, edge_pool], dim=-1)
        graph_emb = F.relu(self.graph_fuse(fused))
        graph_emb = F.dropout(graph_emb, p=self.dropout, training=self.training)
        out = self.classifier(graph_emb)
        return out, graph_emb


def build_gcn_model(
    arch: str,
    *,
    num_classes: int,
    num_node_types: int,
    type_embed_dim: int,
    n2v_dim: int,
    in_dim: int,
    hidden_dim: int,
    num_layers: int,
    dropout: float,
    biaff_dim: int,
    num_relations: int = NUM_RELATIONS,
) -> nn.Module:
    if arch == "joern_rgcn":
        return JoernRGCNClassifier(
            num_node_types=num_node_types,
            type_embed_dim=type_embed_dim,
            n2v_dim=n2v_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            num_relations=num_relations,
            dropout=dropout,
            biaff_dim=biaff_dim,
        )
    if arch == "standard":
        return GCNClassifier(
            in_dim=in_dim,
            hidden_dim=hidden_dim,
            num_classes=num_classes,
            num_layers=num_layers,
            dropout=dropout,
            biaff_dim=biaff_dim,
        )
    raise ValueError(f"Unknown GCN arch: {arch}")
