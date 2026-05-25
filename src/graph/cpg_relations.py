"""Joern CPG14 edge relation ids for multi-relational GCN."""

from __future__ import annotations

REL_AST = 0
REL_CFG = 1
REL_DDG = 2
REL_CDG = 3
NUM_RELATIONS = 4

_REL_MAP = {
    "AST": REL_AST,
    "CFG": REL_CFG,
    "DDG": REL_DDG,
    "CDG": REL_CDG,
    "PDG": REL_DDG,  # alias
}


def edge_type_id(edge_type: str | None) -> int:
    if not edge_type:
        return REL_AST
    key = str(edge_type).strip().upper()
    key = key.split(":")[0].strip()
    return _REL_MAP.get(key, REL_AST)
