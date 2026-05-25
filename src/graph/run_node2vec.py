"""
Step 10.2: Node2vec trên từng CPG (JSON) — random walk có bias (p, q), skip-gram, negative sampling.

Lý thuyết (Grover & Leskovec, KDD 2016 — node2vec):
  - Random walk hai tham số p (lặp lại nút trước), q (khám phá xa / BFS-DFS trade-off).
  - Học embedding nút bằng Skip-gram + negative sampling (Word2Vec / Gensim, sg=1, hs=0).

Mặc định số bước đi bộ bám paper §4.1 / Table 1 (BlogCatalog-style): walk_length=80, num_walks=10.
Đổi CPG (ví dụ Joern khác phiên bản) → chạy lại script này + 10.3 trở đi để đồng bộ.

Input:  data/interim/cpg/<sample_id>.json
        metadata/labels_all_with_split.csv
Output: data/processed/node_embeddings/<sample_id>_nodes.npy  (num_nodes × dimensions)
        data/processed/node_embeddings/all_embeddings.npz      (graph-level mean — tham khảo)
        data/processed/node_embeddings/type_vocab.json          (fallback cho prepare_graph)
        data/processed/node_embeddings/projection_matrix.npy    (fallback type one-hot × proj)
        data/processed/node_embeddings/node2vec_config.json     (siêu tham số + tham chiếu)

Cần: pip install node2vec networkx gensim (xem requirements-graph.txt)

Usage:
  python src/graph/run_node2vec.py
  python src/graph/run_node2vec.py --resume --jobs 6
  python src/graph/run_node2vec.py --dimensions 128 --p 1 --q 0.5
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

_GDIR = Path(__file__).resolve().parent
if str(_GDIR) not in sys.path:
    sys.path.insert(0, str(_GDIR))

from node2vec_embed import default_node2vec_params, embed_cpg_nodes  # noqa: E402

# --- type vocab for fallback (prepare_graph nếu thiếu _nodes.npy) -----------------


def _stable_seed(base_seed: int, sample_id: str) -> int:
    h = hashlib.md5(sample_id.encode("utf-8")).hexdigest()
    return (base_seed + int(h[:8], 16)) % (2**31 - 1)


def _embed_one_graph(task: tuple) -> str:
    """Worker cho ProcessPoolExecutor. Trả về: ok | error."""
    sid, cpg_path_s, out_dir_s, embed_kw = task
    cpg_path = Path(cpg_path_s)
    out_dir = Path(out_dir_s)
    try:
        with open(cpg_path, encoding="utf-8") as f:
            cpg = json.load(f)
        node_mat = embed_cpg_nodes(cpg, **embed_kw)
        if node_mat is None:
            return "error"
        np.save(out_dir / f"{sid}_nodes.npy", node_mat)
        graph_vec = node_mat.mean(axis=0)
        gn = float(np.linalg.norm(graph_vec))
        if gn > 0:
            graph_vec = (graph_vec / gn).astype(np.float32)
        else:
            graph_vec = graph_vec.astype(np.float32)
        np.save(out_dir / f"{sid}.npy", graph_vec)
        return "ok"
    except Exception:
        return "error"


def _resolve_jobs(jobs: int) -> int:
    if jobs > 0:
        return jobs
    ncpu = os.cpu_count() or 4
    return max(1, min(8, ncpu - 1))


def build_type_vocab(cpg_dir: Path, sample_ids: list[str]) -> dict[str, int]:
    types: set[str] = set()
    for sid in sample_ids:
        p = cpg_dir / f"{sid}.json"
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as f:
            cpg = json.load(f)
        for node in cpg.get("nodes") or []:
            types.add(node.get("type", "UNKNOWN"))
    return {t: i for i, t in enumerate(sorted(types))}


def main():
    defaults = default_node2vec_params()
    parser = argparse.ArgumentParser(
        description="Node2vec (Grover & Leskovec 2016) per CPG graph",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--labels_csv",
                        default=r"D:\Chuyen de tot nghiep\metadata\labels_all_with_split.csv")
    parser.add_argument("--cpg_dir",
                        default=r"D:\Chuyen de tot nghiep\data\interim\cpg")
    parser.add_argument("--out_dir",
                        default=r"D:\Chuyen de tot nghiep\data\processed\node_embeddings")
    parser.add_argument(
        "--dimensions",
        type=int,
        default=defaults["dimensions"],
        help="Chiều embedding nút (Word2Vec vector size). Paper dùng 128 trên một số tập; mặc định 64 cho nhẹ.",
    )
    parser.add_argument(
        "--walk_length",
        type=int,
        default=defaults["walk_length"],
        help="Độ dài mỗi random walk (node2vec paper Table 1: 80).",
    )
    parser.add_argument(
        "--num_walks",
        type=int,
        default=defaults["num_walks"],
        help="Số walk xuất phát từ mỗi nút (paper: 10).",
    )
    parser.add_argument(
        "--p",
        type=float,
        default=defaults["p"],
        help="Tham số return — điều khiển khả năng quay lại nút vừa thăm (paper §3.2.2).",
    )
    parser.add_argument(
        "--q",
        type=float,
        default=defaults["q"],
        help="Tham số in-out — BFS vs DFS (paper §3.2.2). p=1,q=1 gần DeepWalk trên đồ thị vô hướng.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=defaults["window"],
        help="Cửa sổ ngữ cảnh Skip-gram (Word2Vec).",
    )
    parser.add_argument(
        "--negative",
        type=int,
        default=defaults["negative"],
        help="Số mẫu âm (negative sampling) mỗi cặp (Gensim Word2Vec).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=defaults["workers"],
        help="Luồng Gensim; mặc định 1 (ổn định trên Windows).",
    )
    parser.add_argument(
        "--batch_words",
        type=int,
        default=defaults["batch_words"],
        help="Kích thước batch nội bộ Word2Vec.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=defaults["seed"],
        help="Seed cho walk / Word2Vec (tái lập thực nghiệm).",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Bỏ qua mẫu đã có <sample_id>_nodes.npy trong --out_dir (chạy tiếp sau khi dừng).",
    )
    parser.add_argument(
        "--progress-every",
        type=int,
        default=200,
        help="In tiến độ mỗi N mẫu.",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Preset nhanh: walk_length=40, num_walks=5 (ablation / máy yếu).",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help=(
            "Số process song song (mỗi process embed 1 CPG). "
            "0 = tự chọn min(8, cpu_count-1). Khuyến nghị 4–6 trên máy 32GB RAM."
        ),
    )
    args = parser.parse_args()
    if args.fast:
        args.walk_length = 40
        args.num_walks = 5

    graph_jobs = _resolve_jobs(args.jobs)
    if graph_jobs > 1 and args.workers > 1:
        print(
            f"NOTE: --jobs {graph_jobs} → Gensim --workers đặt 1/process "
            f"(tránh {graph_jobs * args.workers} luồng CPU)."
        )
        gensim_workers = 1
    else:
        gensim_workers = args.workers

    cpg_dir = Path(args.cpg_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(args.seed)

    with open(args.labels_csv, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    sample_ids = [r["sample_id"] for r in rows]

    n2v_cfg = {
        "dimensions": args.dimensions,
        "walk_length": args.walk_length,
        "num_walks": args.num_walks,
        "p": args.p,
        "q": args.q,
        "window": args.window,
        "negative": args.negative,
        "workers": gensim_workers,
        "graph_jobs": graph_jobs,
        "batch_words": args.batch_words,
        "seed": args.seed,
        "references": defaults["references"],
        "note": (
            "Hussain et al. (Sci Rep 2024) mô tả node2vec ở mức khái niệm; "
            "siêu tham số chi tiết căn cứ Grover & Leskovec (2016) và docs gói `node2vec`."
        ),
    }
    with open(out_dir / "node2vec_config.json", "w", encoding="utf-8") as f:
        json.dump(n2v_cfg, f, indent=2, ensure_ascii=False)

    print("Building type vocabulary (fallback path)...")
    type_vocab = build_type_vocab(cpg_dir, sample_ids)
    vocab_size = len(type_vocab)
    print(f"  Node type vocab size: {vocab_size}")

    projection = np.random.randn(vocab_size, args.dimensions).astype(np.float32)
    projection /= np.sqrt(max(vocab_size, 1))

    embed_kw = dict(
        dimensions=args.dimensions,
        walk_length=args.walk_length,
        num_walks=args.num_walks,
        p=args.p,
        q=args.q,
        window=args.window,
        negative=args.negative,
        workers=gensim_workers,
        batch_words=args.batch_words,
        seed=args.seed,
        quiet=True,
    )

    all_ids: list[str] = []
    all_vecs: list[np.ndarray] = []
    errors = 0
    skipped_resume = 0
    tasks: list[tuple] = []

    for r in rows:
        sid = r["sample_id"]
        cpg_path = cpg_dir / f"{sid}.json"
        nodes_out = out_dir / f"{sid}_nodes.npy"

        if not cpg_path.exists():
            errors += 1
            continue

        if args.resume and nodes_out.is_file():
            skipped_resume += 1
            continue

        kw = dict(
            embed_kw,
            seed=_stable_seed(args.seed, sid),
        )
        tasks.append((sid, str(cpg_path), str(out_dir), kw))

    print(f"Embedding {len(tasks)} graphs (jobs={graph_jobs}, resume skip={skipped_resume}) …")

    done_new = 0

    def _on_done(n_done: int, status: str, sid: str) -> None:
        nonlocal done_new, errors
        if status == "ok":
            done_new += 1
            all_ids.append(sid)
            gv = np.load(out_dir / f"{sid}.npy")
            all_vecs.append(gv)
        else:
            errors += 1

    if graph_jobs <= 1:
        for i, task in enumerate(tasks):
            sid = task[0]
            status = _embed_one_graph(task)
            _on_done(i + 1, status, sid)
            if (i + 1) % args.progress_every == 0:
                print(f"  [{i + 1}/{len(tasks)}] ok={done_new} err={errors} …")
    else:
        with ProcessPoolExecutor(max_workers=graph_jobs) as pool:
            futures = {pool.submit(_embed_one_graph, t): t[0] for t in tasks}
            for i, fut in enumerate(as_completed(futures), start=1):
                sid = futures[fut]
                try:
                    status = fut.result()
                except Exception:
                    status = "error"
                _on_done(i, status, sid)
                if i % args.progress_every == 0:
                    print(f"  [{i}/{len(tasks)}] ok={done_new} err={errors} …")

    if not all_vecs and skipped_resume == 0:
        print("ERROR: Không có embedding nào — kiểm tra cpg_dir và file JSON.")
        return

    # Gộp all_embeddings.npz từ mọi <sid>.npy đã có (kể cả lần chạy trước khi --resume)
    npz_ids: list[str] = []
    npz_vecs: list[np.ndarray] = []
    for r in rows:
        sid = r["sample_id"]
        gf = out_dir / f"{sid}.npy"
        if gf.is_file():
            npz_ids.append(sid)
            npz_vecs.append(np.load(gf))
    if npz_vecs:
        feature_matrix = np.stack(npz_vecs)
        np.savez(
            out_dir / "all_embeddings.npz",
            sample_ids=np.array(npz_ids),
            embeddings=feature_matrix,
        )
    elif all_vecs:
        feature_matrix = np.stack(all_vecs)
        np.savez(
            out_dir / "all_embeddings.npz",
            sample_ids=np.array(all_ids),
            embeddings=feature_matrix,
        )
    else:
        feature_matrix = None

    np.save(out_dir / "projection_matrix.npy", projection)
    with open(out_dir / "type_vocab.json", "w", encoding="utf-8") as f:
        json.dump(type_vocab, f)

    total_done = len(npz_ids) if npz_vecs else len(all_ids)
    print(f"\nDone! New this run: {done_new} | total graph emb on disk: {total_done}")
    print(f"Rows in CSV: {len(rows)} | missing CPG: {errors} | resume skip: {skipped_resume}")
    print(f"Node2vec: dim={args.dimensions}, walk_length={args.walk_length}, "
          f"num_walks={args.num_walks}, p={args.p}, q={args.q}, window={args.window}, "
          f"negative={args.negative}")
    if feature_matrix is not None:
        print(f"Graph-level mean emb shape: {feature_matrix.shape}")
    print(f"Per-graph node feats: <out_dir>/<sample_id>_nodes.npy")
    print(f"Config: {out_dir / 'node2vec_config.json'}")
    print(f"Output: {out_dir}")


if __name__ == "__main__":
    main()
