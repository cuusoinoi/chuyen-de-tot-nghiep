"""
Chuyển file .dot (CPG14 / dotCpg14 từ Joern) sang format CPG JSON của pipeline
(`nodes` + `edges`) để `prepare_graph_dataset.py` đọc được.

Joern xuất nhãn nút dạng HTML, ví dụ:
  "123" [label = <METHOD, 2<BR/>bad> ]
  "456" [label = <&lt;operator&gt;.assignment, 6<BR/>data = &quot;&quot;> ]

Cạnh có loại AST / CFG / DDG / CDG:
  "1" -> "2" [ label = "CFG: " ]

Cần map tên file .dot → sample_id qua joern_manifest.csv (từ materialize_java_for_joern.py).

Usage:
  python scripts/joern/convert_joern_dots_to_cpg_json.py \\
      --dot_dir data/interim/joern_dots \\
      --manifest data/interim/joern_java/joern_manifest.csv \\
      --out_dir data/interim/cpg
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import re
from collections import Counter
from pathlib import Path

# Nút: id [label = <TYPE, line<BR/>text...> ]
_NODE_LINE_RE = re.compile(
    r'^"(\d+)"\s*\[\s*label\s*=\s*<(.+)>\s*\]\s*$',
    re.IGNORECASE,
)

# Cạnh: "src" -> "dst" [ label = "AST: ..." ]
_EDGE_LINE_RE = re.compile(
    r'^"(\d+)"\s*->\s*"(\d+)"\s*\[\s*label\s*=\s*"([^"]*)"\s*\]\s*$',
    re.IGNORECASE,
)

# Định dạng cũ (quoted) — tương thích nếu còn file DOT kiểu (TYPE, ...)
_NODE_QUOTED_RE = re.compile(
    r'"(\d+)"\s*\[\s*label\s*=\s*"((?:\\.|[^"\\])*)"',
    re.MULTILINE,
)


def _unescape_label(text: str) -> str:
    return html.unescape(text).strip()


def _parse_html_node_label(inner: str) -> tuple[str, str]:
    """
    inner: METHOD, 2<BR/>bad  hoặc  &lt;operator&gt;.assignment, 6<BR/>data = &quot;&quot;
    """
    inner = inner.strip()
    if not inner:
        return "UNKNOWN", ""

    if "," in inner:
        typ_part, rest = inner.split(",", 1)
        typ = _unescape_label(typ_part)
        rest = re.sub(r"<BR\s*/?>", " ", rest, flags=re.IGNORECASE)
        rest = re.sub(r"^\s*\d+\s*", "", rest, count=1)
        text = _unescape_label(rest)
    else:
        typ = _unescape_label(inner)
        text = ""

    if not typ:
        typ = "UNKNOWN"
    if len(text) > 256:
        text = text[:253] + "..."
    return typ, text


def _parse_quoted_node_label(label: str) -> tuple[str, str]:
    label = label.replace(r"\"", '"')
    typ = "UNKNOWN"
    if label.startswith("("):
        end = label.find(")")
        if end > 1:
            inner = label[1:end]
            typ = inner.split(",")[0].strip() or "UNKNOWN"
    text = label if len(label) <= 256 else label[:253] + "..."
    return typ, text


def _parse_edge_label(raw: str) -> str:
    raw = raw.strip()
    if not raw:
        return "UNKNOWN"
    # "AST: ", "DDG: readerBuffered", "CFG: "
    if ":" in raw:
        prefix = raw.split(":", 1)[0].strip().upper()
        return prefix or "UNKNOWN"
    return raw.upper()


def dot_to_cpg(dot_text: str) -> dict:
    nodes_by_id: dict[int, dict] = {}
    edges: list[dict] = []
    edge_type_counts: Counter[str] = Counter()
    node_type_counts: Counter[str] = Counter()

    for line in dot_text.splitlines():
        line = line.strip()
        if not line:
            continue

        m_edge = _EDGE_LINE_RE.match(line)
        if m_edge:
            s, d = int(m_edge.group(1)), int(m_edge.group(2))
            etype = _parse_edge_label(m_edge.group(3))
            edge_type_counts[etype] += 1
            if s not in nodes_by_id:
                nodes_by_id[s] = {"id": s, "type": "UNKNOWN", "text": ""}
            if d not in nodes_by_id:
                nodes_by_id[d] = {"id": d, "type": "UNKNOWN", "text": ""}
            edges.append({"src": s, "dst": d, "type": etype})
            continue

        m_node = _NODE_LINE_RE.match(line)
        if m_node:
            nid = int(m_node.group(1))
            if nid in nodes_by_id:
                continue
            typ, text = _parse_html_node_label(m_node.group(2))
            node_type_counts[typ] += 1
            nodes_by_id[nid] = {"id": nid, "type": typ, "text": text}

    # Fallback: quoted labels (DOT cũ / export khác)
    if not nodes_by_id:
        for m in _NODE_QUOTED_RE.finditer(dot_text):
            nid = int(m.group(1))
            if nid in nodes_by_id:
                continue
            typ, text = _parse_quoted_node_label(m.group(2))
            node_type_counts[typ] += 1
            nodes_by_id[nid] = {"id": nid, "type": typ, "text": text}

        if not edges:
            for m in re.finditer(r'"(\d+)"\s*->\s*"(\d+)"', dot_text):
                s, d = int(m.group(1)), int(m.group(2))
                if s not in nodes_by_id:
                    nodes_by_id[s] = {"id": s, "type": "UNKNOWN", "text": ""}
                if d not in nodes_by_id:
                    nodes_by_id[d] = {"id": d, "type": "UNKNOWN", "text": ""}
                edges.append({"src": s, "dst": d, "type": "JOERN_CPG14"})

    meta = {
        "node_type_histogram": dict(node_type_counts.most_common(20)),
        "edge_type_histogram": dict(edge_type_counts.most_common(10)),
        "num_node_types": len(node_type_counts),
    }
    return {
        "nodes": list(nodes_by_id.values()),
        "edges": edges,
        "joern_dot_meta": meta,
    }


def load_stem_to_sample_id(manifest: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    with open(manifest, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            stem = row.get("java_stem", "").strip()
            sid = row.get("sample_id", "").strip()
            if stem and sid:
                out[stem] = sid
    return out


def main() -> None:
    argp = argparse.ArgumentParser(description="Joern DOT → CPG JSON")
    argp.add_argument("--dot_dir", default=None, help="Thư mục chứa *.dot")
    argp.add_argument(
        "--manifest",
        default=None,
        help="joern_manifest.csv từ materialize_java_for_joern.py",
    )
    argp.add_argument(
        "--out_dir",
        default="data/interim/cpg",
        help="Thư mục ghi <sample_id>.json",
    )
    argp.add_argument(
        "--sample-dot",
        default=None,
        help="Chỉ parse một file .dot (in thống kê type, không ghi hàng loạt).",
    )
    args = argp.parse_args()

    if args.sample_dot:
        cpg = dot_to_cpg(Path(args.sample_dot).read_text(encoding="utf-8", errors="ignore"))
        print(json.dumps(cpg.get("joern_dot_meta", {}), indent=2, ensure_ascii=False))
        print("nodes:", len(cpg["nodes"]), "edges:", len(cpg["edges"]))
        print("sample types:", [n["type"] for n in cpg["nodes"][:8]])
        return

    if not args.dot_dir or not args.manifest:
        argp.error("--dot_dir và --manifest bắt buộc khi không dùng --sample-dot")

    dot_dir = Path(args.dot_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem_map = load_stem_to_sample_id(Path(args.manifest))

    n_ok = 0
    n_skip = 0
    all_node_types: Counter[str] = Counter()
    all_edge_types: Counter[str] = Counter()
    n_unknown_nodes = 0

    for dot_path in sorted(dot_dir.glob("*.dot")):
        stem = dot_path.stem
        sid = stem_map.get(stem)
        if not sid:
            n_skip += 1
            continue
        cpg = dot_to_cpg(dot_path.read_text(encoding="utf-8", errors="ignore"))
        for n in cpg["nodes"]:
            all_node_types[n.get("type", "UNKNOWN")] += 1
            if n.get("type") == "UNKNOWN":
                n_unknown_nodes += 1
        for e in cpg["edges"]:
            all_edge_types[e.get("type", "UNKNOWN")] += 1
        out_path = out_dir / f"{sid}.json"
        out_path.write_text(json.dumps(cpg, ensure_ascii=False), encoding="utf-8")
        n_ok += 1

    print(f"Converted: {n_ok} -> {out_dir}")
    print(f"Skipped (no manifest match): {n_skip}")
    print(f"Distinct node types (global): {len(all_node_types)}")
    print(f"Top node types: {all_node_types.most_common(12)}")
    print(f"Edge types: {dict(all_edge_types)}")
    print(f"Nodes still UNKNOWN: {n_unknown_nodes} / {sum(all_node_types.values())}")


if __name__ == "__main__":
    main()
