"""
Joern theo shard — tránh import ~20k file một lần (0 dot lâu, dễ OOM / khó theo dõi).

Mỗi shard: thư mục tạm chỉ chứa ~N file .java (hardlink từ joern_java/) → importCode nhỏ hơn
→ .dot ghi chung vào data/interim/joern_dots/. Chạy **tuần tự** trên laptop 32GB.

Usage (đã materialize 9.1 xong):
  $env:JAVA_OPTS="-Xmx14g"
  python scripts/joern/run_joern_shards.py --shard-size 2000 --joern-exe "C:\\joern-cli\\joern.bat"

Chỉ một shard (debug):
  python scripts/joern/run_joern_shards.py --shard-size 2000 --shard-index 0 --joern-exe "..."

Sau tất cả shard xong:
  python scripts/joern/run_joern_pipeline.py --steps convert --skip-joern --require-dots
"""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from run_joern_pipeline import try_joern_export  # noqa: E402


def _load_manifest(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _shard_rows(rows: list[dict], shard_size: int, shard_index: int) -> list[dict]:
    start = shard_index * shard_size
    end = start + shard_size
    return rows[start:end]


def _link_or_copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _prepare_shard_dir(
    rows: list[dict],
    shard_dir: Path,
    java_source: Path,
) -> Path:
    java_dir = shard_dir / "java"
    java_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shard_dir / "manifest.csv"
    out_rows: list[dict] = []

    for row in rows:
        stem = row.get("java_stem", "")
        if not stem:
            continue
        src = java_source / f"{stem}.java"
        if not src.is_file():
            src_path = Path(row.get("java_path", ""))
            if src_path.is_file():
                src = src_path
            else:
                continue
        dst = java_dir / f"{stem}.java"
        _link_or_copy(src.resolve(), dst)
        out_rows.append(
            {
                "sample_id": row["sample_id"],
                "java_path": str(dst.resolve()),
                "java_stem": stem,
            }
        )

    with open(manifest_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sample_id", "java_path", "java_stem"])
        w.writeheader()
        w.writerows(out_rows)

    return java_dir


def _dots_done(rows: list[dict], dot_dir: Path) -> int:
    n = 0
    for row in rows:
        stem = row.get("java_stem", "")
        if stem and (dot_dir / f"{stem}.dot").is_file():
            n += 1
    return n


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    p = argparse.ArgumentParser(description="Joern CPG theo shard (tuan tu)")
    p.add_argument(
        "--manifest",
        type=Path,
        default=_REPO / "data" / "interim" / "joern_java" / "joern_manifest.csv",
    )
    p.add_argument(
        "--java-source",
        type=Path,
        default=_REPO / "data" / "interim" / "joern_java",
        help="Thư mục đã materialize (9.1)",
    )
    p.add_argument(
        "--dot-dir",
        type=Path,
        default=_REPO / "data" / "interim" / "joern_dots",
    )
    p.add_argument(
        "--shard-work",
        type=Path,
        default=_REPO / "data" / "interim" / "joern_shards",
    )
    p.add_argument("--shard-size", type=int, default=2000, help="Số mẫu mỗi shard (~2000 khuyến nghị)")
    p.add_argument(
        "--shard-index",
        type=int,
        default=None,
        help="Chỉ chạy shard này (0-based). Bỏ trống = chạy lần lượt tất cả shard còn thiếu",
    )
    p.add_argument("--joern-exe", default="joern")
    p.add_argument(
        "--joern-script",
        type=Path,
        default=_REPO / "scripts" / "joern" / "joern_export_dots_template.sc",
    )
    p.add_argument(
        "--skip-complete",
        action="store_true",
        default=True,
        help="Bỏ shard nếu đủ .dot (mặc định bật)",
    )
    p.add_argument(
        "--no-skip-complete",
        action="store_false",
        dest="skip_complete",
        help="Chạy lại shard dù đã có .dot",
    )
    args = p.parse_args()

    if not args.manifest.is_file():
        print(f"ERROR: Không có manifest: {args.manifest}")
        return 2

    rows = _load_manifest(args.manifest)
    if not rows:
        print("ERROR: manifest rỗng")
        return 2

    total = len(rows)
    n_shards = (total + args.shard_size - 1) // args.shard_size
    dot_dir = args.dot_dir.resolve()
    dot_dir.mkdir(parents=True, exist_ok=True)

    indices = (
        [args.shard_index]
        if args.shard_index is not None
        else list(range(n_shards))
    )

    if args.shard_index is not None and not (0 <= args.shard_index < n_shards):
        print(f"ERROR: shard-index phải trong [0, {n_shards - 1}]")
        return 2

    print(f"Manifest: {total} mẫu → {n_shards} shard × ~{args.shard_size}")
    print(f"JAVA_OPTS={os.environ.get('JAVA_OPTS') or os.environ.get('JAVA_TOOL_OPTIONS') or '(chưa set)'}")
    print("Khuyến nghị: chạy TUẦN TỰ, không mở 2 Joern song song trên 32GB RAM.\n")

    for idx in indices:
        shard_rows = _shard_rows(rows, args.shard_size, idx)
        if not shard_rows:
            continue

        done = _dots_done(shard_rows, dot_dir)
        if args.skip_complete and done >= len(shard_rows):
            print(f"[shard {idx + 1}/{n_shards}] đủ {done}/{len(shard_rows)} .dot — bỏ qua")
            continue

        shard_dir = args.shard_work / f"shard_{idx:03d}"
        print(
            f"\n[shard {idx + 1}/{n_shards}] {len(shard_rows)} file "
            f"(đã có {done} .dot) → {shard_dir}"
        )
        java_dir = _prepare_shard_dir(shard_rows, shard_dir, args.java_source.resolve())

        rc = try_joern_export(
            _REPO,
            args.joern_exe,
            args.joern_script,
            java_dir,
            dot_dir,
        )
        if rc != 0:
            print(f"ERROR: shard {idx} thất bại (exit {rc}). Sửa lỗi rồi chạy lại:")
            print(
                f"  python scripts/joern/run_joern_shards.py --shard-size {args.shard_size} "
                f"--shard-index {idx} --joern-exe \"{args.joern_exe}\""
            )
            return rc

        done_after = _dots_done(shard_rows, dot_dir)
        print(f"[shard {idx + 1}/{n_shards}] xong — .dot trong shard: {done_after}/{len(shard_rows)}")

    total_dots = sum(1 for _ in dot_dir.glob("*.dot"))
    print(f"\nTổng .dot trong {dot_dir}: {total_dots} / {total}")
    if total_dots > 0:
        print(
            "Convert JSON:\n"
            "  python scripts/joern/run_joern_pipeline.py --steps convert --skip-joern --require-dots"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
