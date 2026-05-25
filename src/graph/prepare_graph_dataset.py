"""

Step 10.3: Convert CPG + node features into PyTorch Geometric Data objects.



Node features (`--node-features`):

  - `types`: one-hot Joern type × projection (baseline ~0.41 F1)

  - `learned` (khuyến nghị): embedding type học được + edge_type AST/CFG/DDG/CDG (không node2vec)

  - `learned_concat`, `concat`, `node2vec`: ablation — xem --help



Dùng `--arch joern_rgcn` ở train_gcn khi build với `learned` / `learned_concat`.



Usage:

  python src/graph/prepare_graph_dataset.py --node-features learned

  python src/graph/train_gcn.py --arch joern_rgcn ...

"""



import csv

import json

import argparse

import sys

from pathlib import Path



_GDIR = Path(__file__).resolve().parent

_GP = _GDIR.parent

for _p in (_GDIR, _GP):

    if str(_p) not in sys.path:

        sys.path.insert(0, str(_p))



from label_rows import default_labels_csv  # noqa: E402

from collections import Counter

import numpy as np
import torch



from graph_data import build_pyg_from_cpg  # noqa: E402





def load_type_vocab_and_proj(emb_dir: Path):

    with open(emb_dir / "type_vocab.json", encoding="utf-8") as f:

        vocab = json.load(f)

    proj = np.load(emb_dir / "projection_matrix.npy")

    return vocab, proj





def main():

    _META = Path(__file__).resolve().parents[2] / "metadata"

    parser = argparse.ArgumentParser(description="Prepare PyG graph dataset")

    parser.add_argument("--labels_csv", default=None)

    parser.add_argument("--no_train_balanced", action="store_true")

    parser.add_argument("--cpg_dir", default=r"D:\Chuyen de tot nghiep\data\interim\cpg")

    parser.add_argument("--emb_dir", default=r"D:\Chuyen de tot nghiep\data\processed\node_embeddings")

    parser.add_argument("--out_dir", default=r"D:\Chuyen de tot nghiep\data\processed\graph")

    parser.add_argument(

        "--node-features",

        choices=("types", "node2vec", "concat", "learned", "learned_concat"),

        default="learned",

        help="learned + train_gcn --arch joern_rgcn: tận dụng CPG14 Joern (không cần node2vec).",

    )

    args = parser.parse_args()



    if args.labels_csv:

        labels_path = Path(args.labels_csv)

    elif args.no_train_balanced:

        labels_path = _META / "labels_all_with_split.csv"

    else:

        labels_path = default_labels_csv(_META)

        if labels_path.name == "labels_all_with_split.csv":

            print(

                "NOTE: Chưa có labels_pipeline.csv — đồ thị train chưa oversample. "

                "Chạy scripts/balance_and_report.py."

            )



    cpg_dir = Path(args.cpg_dir)

    emb_dir = Path(args.emb_dir)

    out_dir = Path(args.out_dir)

    out_dir.mkdir(parents=True, exist_ok=True)



    type_vocab, projection = load_type_vocab_and_proj(emb_dir)

    print(f"Type vocab: {len(type_vocab)} types, projection: {projection.shape}")

    print(f"Node features mode: {args.node_features}")

    print(f"Labels: {labels_path}")



    with open(labels_path, encoding="utf-8") as f:

        rows = list(csv.DictReader(f))



    split_data = {"train": [], "val": [], "test": []}

    errors = 0

    n2v_dim = 0



    for i, r in enumerate(rows):

        sid = r["sample_id"]

        split = r["split"]

        label = int(r["label_id"])



        cpg_path = cpg_dir / f"{sid}.json"

        if not cpg_path.exists():

            errors += 1

            continue



        with open(cpg_path, encoding="utf-8") as f:

            cpg = json.load(f)



        data = build_pyg_from_cpg(

            cpg,

            label,

            type_vocab=type_vocab,

            projection=projection,

            emb_dir=emb_dir,

            sample_id=sid,

            node_features=args.node_features,

        )

        if data is None:

            errors += 1

            continue



        data.sample_id = sid

        n2v_dim = int(getattr(data, "n2v_dim", 0))

        split_data[split].append(data)



        if (i + 1) % 2000 == 0:

            print(f"  Processed {i + 1}/{len(rows)} ...")



    meta = {

        "node_features": args.node_features,

        "num_node_types": len(type_vocab),

        "n2v_dim": n2v_dim,

        "has_edge_type": True,

        "recommended_gcn_arch": (

            "joern_rgcn"

            if args.node_features in ("learned", "learned_concat")

            else "standard"

        ),

    }

    with open(out_dir / "graph_dataset_meta.json", "w", encoding="utf-8") as f:

        json.dump(meta, f, indent=2)



    for split, data_list in split_data.items():

        out_path = out_dir / f"{split}.pt"

        torch.save(data_list, out_path)

        label_counts = Counter(d.y.item() for d in data_list)

        print(f"  {split}: {len(data_list)} graphs, labels: {dict(sorted(label_counts.items()))}")



    print(f"\nDone! Errors: {errors}")

    print(f"Output: {out_dir}")

    print(f"Meta: {out_dir / 'graph_dataset_meta.json'}")

    if meta["recommended_gcn_arch"] == "joern_rgcn":

        print("Train: python src/graph/train_gcn.py --arch joern_rgcn ...")





if __name__ == "__main__":

    main()


