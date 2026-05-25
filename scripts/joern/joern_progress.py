"""
Theo dõi tiến độ pipeline Joern (PowerShell / terminal riêng — không cần dừng job đang chạy).

Giai đoạn:
  1) importCode     — thường 0 file .dot; % chính xác không có trong repo (xem cửa sổ Joern / java còn chạy)
  2) xuất DOT       — đếm *.dot / số .java → %
  3) convert JSON   — đếm cpg/*.json / số .dot (hoặc .java) → %

Usage (repo root):
  python scripts/joern/joern_progress.py
  python scripts/joern/joern_progress.py --watch 30
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path


def _repo() -> Path:
    return Path(__file__).resolve().parents[2]


def _count_glob(d: Path, pattern: str) -> int:
    if not d.is_dir():
        return 0
    return sum(1 for _ in d.glob(pattern))


def _expected_from_manifest(manifest: Path) -> int | None:
    if not manifest.is_file():
        return None
    with open(manifest, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    return len(rows) if rows else None


def _java_running() -> bool:
    if sys.platform == "win32":
        r = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq java.exe", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        out = (r.stdout or "").lower()
        return "java.exe" in out and "no tasks" not in out
    r = subprocess.run(["pgrep", "-x", "java"], capture_output=True)
    return r.returncode == 0


def _pct(n: int, total: int) -> str:
    if total <= 0:
        return "—"
    return f"{100.0 * n / total:.1f}%"


def report(repo: Path) -> str:
    java_dir = repo / "data" / "interim" / "joern_java"
    dot_dir = repo / "data" / "interim" / "joern_dots"
    cpg_dir = repo / "data" / "interim" / "cpg"
    manifest = java_dir / "joern_manifest.csv"

    n_java = _count_glob(java_dir, "*.java")
    n_dot = _count_glob(dot_dir, "*.dot")
    n_json = _count_glob(cpg_dir, "*.json")
    expected = _expected_from_manifest(manifest) or n_java
    java_on = _java_running()

    lines = [
        f"Repo: {repo}",
        f"Mục tiêu (manifest / .java): {expected}",
        f"  joern_java/*.java : {n_java}",
        f"  joern_dots/*.dot  : {n_dot}  ({_pct(n_dot, expected)} — giai đoạn xuất DOT)",
        f"  cpg/*.json        : {n_json} ({_pct(n_json, expected)} — sau convert)",
        f"Process java.exe    : {'đang chạy' if java_on else 'không thấy'}",
    ]

    if n_dot == 0 and n_json == 0 and java_on:
        lines.append(
            "→ Đang import CPG (importCode): .dot vẫn 0 là bình thường. "
            "% import không hiện ở đây — xem log cửa sổ đang chạy run_joern_pipeline.py."
        )
    elif n_dot == 0 and n_json == 0 and not java_on:
        lines.append(
            "→ Không có .dot/json và không có java: pipeline có thể đã dừng/lỗi — mở lại terminal Joern."
        )
    elif 0 < n_dot < expected:
        lines.append("→ Đang xuất DOT (wrote … trong log Joern).")
    elif n_dot >= expected * 0.99 and n_json < n_dot:
        lines.append("→ Import + DOT gần xong; chờ hoặc chạy bước convert.")
    elif n_json >= expected * 0.99:
        lines.append("→ Gần xong Bước 9. Chạy: python src/graph/build_cpg.py")

    return "\n".join(lines)


def _stdout_utf8() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main() -> int:
    _stdout_utf8()
    p = argparse.ArgumentParser(description="Tiến độ Joern (dot/json vs manifest)")
    p.add_argument("--repo", type=Path, default=_repo())
    p.add_argument(
        "--watch",
        type=int,
        metavar="SEC",
        default=0,
        help="Lặp mỗi SEC giây (Ctrl+C dừng)",
    )
    args = p.parse_args()
    repo = args.repo.resolve()

    if args.watch <= 0:
        print(report(repo))
        return 0

    try:
        while True:
            print(report(repo))
            print("-" * 60)
            time.sleep(args.watch)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
