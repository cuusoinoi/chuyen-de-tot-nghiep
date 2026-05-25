"""
Node2vec (Grover & Leskovec, KDD 2016) trên một CPG đã lưu dạng JSON.

- Biased random walks (tham số p, q).
- Skip-gram + negative sampling qua Gensim Word2Vec (sg=1, negative>0).

Tham chiếu:
  Grover, A., & Leskovec, J. (2016). node2vec: Scalable Feature Learning for Networks.
  https://arxiv.org/abs/1607.00653
  Mặc định tham số đi bộ / walk: theo repo tham chiếu và mục 4.1 paper (walk_length=80, num_walks=10).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np

# Optional heavy deps — import khi gọi embed
_node2vec_cls = None


def _get_node2vec():
    global _node2vec_cls
    if _node2vec_cls is None:
        from node2vec import Node2Vec as _NV

        _node2vec_cls = _NV
    return _node2vec_cls


def cpg_to_nx_undirected(cpg: dict) -> nx.Graph:
    """Chỉ số nút 0..n-1 khớp thứ tự `cpg['nodes']` (đồng bộ Joern / mọi CPG JSON)."""
    nodes = cpg.get("nodes") or []
    n = len(nodes)
    id_to_idx = {nod["id"]: i for i, nod in enumerate(nodes)}
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for e in cpg.get("edges") or []:
        s = id_to_idx.get(e["src"])
        d = id_to_idx.get(e["dst"])
        if s is not None and d is not None and s != d:
            G.add_edge(s, d)
    return G


def default_node2vec_params() -> dict[str, Any]:
    """Mặc định có thể trace về paper + tài liệu gốc."""
    return {
        "dimensions": 64,
        "walk_length": 80,
        "num_walks": 10,
        "p": 1.0,
        "q": 1.0,
        "window": 10,
        "negative": 5,
        "workers": 1,
        "batch_words": 4,
        "seed": 42,
        "references": [
            "Grover & Leskovec (2016) node2vec — biased random walks; Table 1 / §4.1: "
            "walk_length=80, num_walks=10 cho BlogCatalog / other networks.",
            "Skip-gram + negative sampling: Word2Vec (Mikolov et al.); node2vec dùng Gensim với sg=1.",
            "p,q: điều chỉnh BFS/DFS; p=1,q=1 tương đương DeepWalk trên đồ thị vô hướng.",
        ],
    }


def embed_cpg_nodes(
    cpg: dict,
    *,
    dimensions: int = 64,
    walk_length: int = 80,
    num_walks: int = 10,
    p: float = 1.0,
    q: float = 1.0,
    window: int = 10,
    negative: int = 5,
    workers: int = 4,
    batch_words: int = 4,
    seed: int | None = 42,
    quiet: bool = True,
) -> np.ndarray | None:
    """
    Trả về ma trận (num_nodes, dimensions) float32; None nếu < 2 nút hoặc không có cạnh hợp lệ.
    """
    nodes = cpg.get("nodes") or []
    num_nodes = len(nodes)
    if num_nodes < 2:
        return None

    G = cpg_to_nx_undirected(cpg)
    if G.number_of_edges() == 0:
        return np.zeros((num_nodes, dimensions), dtype=np.float32)

    Node2Vec = _get_node2vec()
    n2v = Node2Vec(
        G,
        dimensions=dimensions,
        walk_length=walk_length,
        num_walks=num_walks,
        p=p,
        q=q,
        workers=workers,
        quiet=quiet,
        seed=seed,
    )
    w2v = n2v.fit(
        window=window,
        min_count=1,
        batch_words=batch_words,
        sg=1,
        hs=0,
        negative=negative,
        seed=seed,
    )

    emb = np.zeros((num_nodes, dimensions), dtype=np.float32)
    for i in range(num_nodes):
        key = str(i)
        if key in w2v.wv:
            emb[i] = w2v.wv[key].astype(np.float32, copy=False)
    return emb


def load_node2vec_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return default_node2vec_params()
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    base = default_node2vec_params()
    for k in (
        "dimensions",
        "walk_length",
        "num_walks",
        "p",
        "q",
        "window",
        "negative",
        "workers",
        "batch_words",
        "seed",
    ):
        if k in data:
            base[k] = data[k]
    return base
