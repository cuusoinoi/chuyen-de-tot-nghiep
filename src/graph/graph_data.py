"""Build PyG Data from Joern CPG JSON (shared by prepare_graph + predict)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data

from cpg_relations import edge_type_id


def type_node_features(
    nodes: list,
    type_vocab: dict,
    projection: np.ndarray,
) -> np.ndarray:
    vocab_size = len(type_vocab)
    type_indices = [type_vocab.get(n.get("type"), 0) for n in nodes]
    one_hot = np.zeros((len(nodes), vocab_size), dtype=np.float32)
    for i, tid in enumerate(type_indices):
        one_hot[i, tid] = 1.0
    return one_hot @ projection


def node_type_indices(nodes: list, type_vocab: dict) -> torch.Tensor:
    return torch.tensor(
        [type_vocab.get(n.get("type"), 0) for n in nodes],
        dtype=torch.long,
    )


def node2vec_features(emb_dir: Path, sample_id: str, num_nodes: int) -> np.ndarray | None:
    n2v_path = emb_dir / f"{sample_id}_nodes.npy"
    if not n2v_path.is_file():
        return None
    x = np.load(n2v_path).astype(np.float32, copy=False)
    if x.shape[0] != num_nodes:
        return None
    return x


def build_edge_tensors(
    edges: list,
    node_id_to_idx: dict,
) -> tuple[torch.Tensor, torch.Tensor]:
    src_list, dst_list, et_list = [], [], []
    for e in edges:
        si = node_id_to_idx.get(e["src"])
        di = node_id_to_idx.get(e["dst"])
        if si is None or di is None:
            continue
        src_list.append(si)
        dst_list.append(di)
        et_list.append(edge_type_id(e.get("type")))

    if not src_list:
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_type = torch.zeros(0, dtype=torch.long)
    else:
        edge_index = torch.tensor([src_list, dst_list], dtype=torch.long)
        edge_type = torch.tensor(et_list, dtype=torch.long)
    return edge_index, edge_type


def build_pyg_from_cpg(
    cpg: dict,
    label: int,
    *,
    type_vocab: dict,
    projection: np.ndarray,
    emb_dir: Path | None,
    sample_id: str,
    node_features: str = "types",
    n2v_override: np.ndarray | None = None,
) -> Data | None:
    nodes = cpg["nodes"]
    edges = cpg["edges"]
    num_nodes = len(nodes)
    if num_nodes < 2:
        return None

    node_id_to_idx = {n["id"]: i for i, n in enumerate(nodes)}
    edge_index, edge_type = build_edge_tensors(edges, node_id_to_idx)
    node_type = node_type_indices(nodes, type_vocab)

    x_type = type_node_features(nodes, type_vocab, projection)
    if n2v_override is not None:
        x_n2v = n2v_override if n2v_override.shape[0] == num_nodes else None
    else:
        x_n2v = node2vec_features(emb_dir, sample_id, num_nodes) if emb_dir else None

    if node_features == "types":
        x = torch.from_numpy(x_type)
        n2v_dim = 0
    elif node_features == "node2vec":
        if x_n2v is None:
            x = torch.from_numpy(x_type)
        else:
            x = torch.from_numpy(x_n2v)
        n2v_dim = 0 if x_n2v is None else x_n2v.shape[1]
    elif node_features == "concat":
        if x_n2v is None:
            return None
        x = torch.from_numpy(np.concatenate([x_type, x_n2v], axis=1))
        n2v_dim = x_n2v.shape[1]
    elif node_features == "learned":
        x = torch.zeros(num_nodes, 1, dtype=torch.float32)
        n2v_dim = 0
    elif node_features == "learned_concat":
        if x_n2v is None:
            return None
        x = torch.from_numpy(x_n2v)
        n2v_dim = x_n2v.shape[1]
    else:
        raise ValueError(f"Unknown node_features: {node_features}")

    data = Data(
        x=x,
        edge_index=edge_index,
        edge_type=edge_type,
        node_type=node_type,
        y=torch.tensor([label], dtype=torch.long),
        num_nodes=num_nodes,
    )
    data.n2v_dim = n2v_dim
    data.node_features_mode = node_features
    return data
