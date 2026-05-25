"""
Điều phối pipeline CPG: materialize .java → Joern headless (DOT) → JSON.

Mặc định chạy đủ 3 bước (cần `joern` trên PATH + script .sc khớp phiên bản).

Usage:
  # Đầy đủ — khuyến nghị (sau Bước 7, labels_pipeline.csv)
  python scripts/joern/run_joern_pipeline.py

  # Chỉ convert (đã có joern_dots từ lần chạy trước)
  python scripts/joern/run_joern_pipeline.py --steps materialize,convert --skip-joern

  # Một snippet (predict / demo)
  python scripts/joern/cpg_from_snippet.py --code_file sample.java --sample_id demo_001

Environment:
  JAVA_TOOL_OPTIONS, JAVA_OPTS — heap cho Joern (ví dụ -Xmx14g trên máy 32GB).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def _root() -> Path:
    return Path(__file__).resolve().parents[2]


def run_materialize(repo: Path, labels_csv: Path | None) -> int:
    script = repo / "scripts" / "joern" / "materialize_java_for_joern.py"
    cmd = [sys.executable, str(script)]
    if labels_csv is not None and labels_csv.is_file():
        cmd.extend(["--labels_csv", str(labels_csv)])
    print("[1/3] materialize_java_for_joern.py ...")
    return subprocess.call(cmd, cwd=str(repo))


def run_convert(repo: Path, dot_dir: Path, manifest: Path, out_dir: Path) -> int:
    script = repo / "scripts" / "joern" / "convert_joern_dots_to_cpg_json.py"
    print("[3/3] convert_joern_dots_to_cpg_json.py ...")
    return subprocess.call(
        [
            sys.executable,
            str(script),
            "--dot_dir",
            str(dot_dir),
            "--manifest",
            str(manifest),
            "--out_dir",
            str(out_dir),
        ],
        cwd=str(repo),
    )


def try_joern_export(
    repo: Path,
    joern_exe: str,
    export_script: Path,
    java_dir: Path,
    dot_out: Path,
    *,
    joern_cwd: Path | None = None,
    joern_project: str = "INFER_SRC",
) -> int:
    """Gọi Joern headless. Đường dẫn: env JOERN_* (path có space) hoặc -J-Djoern.* (path không space)."""
    from joern_resolve import joern_jvm_arg, resolve_joern_executable

    exe_path = resolve_joern_executable(joern_exe)
    if not exe_path:
        print(f"ERROR: Không tìm thấy Joern thực thi được (đã thử '{joern_exe}', joern.bat).")
        print("  Windows: dùng --joern-exe \"C:\\joern-cli\\joern.bat\"")
        print("  Tải bản joern-cli **Windows** từ GitHub releases (không dùng script Linux).")
        return 127

    if not export_script.is_file():
        print(f"ERROR: Không có file script: {export_script}")
        return 2

    dot_out.mkdir(parents=True, exist_ok=True)
    java_dir = java_dir.resolve()
    dot_out = dot_out.resolve()
    script_path = export_script.resolve()

    # Windows: luôn dùng env — -J-Djoern.out=C:\Users\... bị tách/escape (\U, \j…)
    java_s = str(java_dir).replace("\\", "/")
    out_s = str(dot_out).replace("\\", "/")
    use_env = sys.platform == "win32" or (" " in java_s) or (" " in out_s)

    env = os.environ.copy()
    env["JOERN_PROJECT"] = joern_project
    cmd: list[str] = [exe_path]
    run_cwd = str((joern_cwd or repo).resolve())

    print(f"[2/3] Joern (headless): {exe_path}")
    print(f"      cwd={run_cwd}")
    print(f"      JOERN_PROJECT={joern_project}")
    if use_env:
        env["JOERN_JAVA_DIR"] = java_s
        env["JOERN_OUT"] = out_s
        print(f"      JOERN_JAVA_DIR={java_s}")
        print(f"      JOERN_OUT={out_s}")
        if sys.platform == "win32":
            print("      (Windows: env vars, tranh -J-D voi backslash)")
        else:
            print("      (duong dan co dau cach: env, khong -J-D)")
    else:
        cmd.append(joern_jvm_arg("joern.java.dir", java_dir))
        cmd.append(joern_jvm_arg("joern.out", dot_out))
        print(f"      {cmd[1]}")
        print(f"      {cmd[2]}")

    cmd.extend(["--script", str(script_path)])
    proc = subprocess.run(
        cmd,
        cwd=run_cwd,
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc.stdout:
        print(proc.stdout[-8000:] if len(proc.stdout) > 8000 else proc.stdout)
    if proc.stderr:
        print(proc.stderr[-8000:] if len(proc.stderr) > 8000 else proc.stderr, file=sys.stderr)
    return proc.returncode


def count_dots(dot_dir: Path) -> int:
    if not dot_dir.is_dir():
        return 0
    return sum(1 for p in dot_dir.iterdir() if p.suffix.lower() == ".dot")


def main() -> int:
    repo = _root()
    default_java = repo / "data" / "interim" / "joern_java"
    default_manifest = default_java / "joern_manifest.csv"
    default_dots = repo / "data" / "interim" / "joern_dots"
    default_cpg = repo / "data" / "interim" / "cpg"
    default_labels = repo / "metadata" / "labels_pipeline.csv"

    p = argparse.ArgumentParser(
        description="Pipeline CPG: materialize → Joern headless → JSON",
    )
    p.add_argument(
        "--steps",
        default="materialize,joern,convert",
        help="materialize | joern | convert — phân tách bằng dấu phẩy",
    )
    p.add_argument(
        "--labels-csv",
        type=Path,
        default=default_labels,
        help="CSV nhãn (mặc định metadata/labels_pipeline.csv)",
    )
    p.add_argument("--dot-dir", type=Path, default=default_dots)
    p.add_argument("--manifest", type=Path, default=default_manifest)
    p.add_argument("--cpg-out", type=Path, default=default_cpg)
    p.add_argument("--java-dir", type=Path, default=default_java)
    p.add_argument(
        "--skip-joern",
        action="store_true",
        help="Bỏ bước Joern (chỉ dùng khi đã có *.dot trong --dot-dir)",
    )
    p.add_argument(
        "--joern-export-dot",
        action="store_true",
        help="(Tương thích cũ) Bật bước Joern nếu --steps không có 'joern'",
    )
    p.add_argument("--joern-exe", default="joern", help="Tên hoặc đường dẫn lệnh joern")
    p.add_argument(
        "--joern-script",
        type=Path,
        default=repo / "scripts" / "joern" / "joern_export_dots_template.sc",
        help="Script Scala cho Joern --script",
    )
    p.add_argument(
        "--require-dots",
        action="store_true",
        help="Bước convert: báo lỗi nếu dot_dir không có file .dot",
    )
    args = p.parse_args()

    steps = {s.strip().lower() for s in args.steps.split(",") if s.strip()}
    run_joern = ("joern" in steps or args.joern_export_dot) and not args.skip_joern

    if "materialize" in steps:
        labels = args.labels_csv if args.labels_csv.is_file() else None
        if labels is None:
            print(f"WARN: Không thấy {args.labels_csv} — materialize dùng default trong script con.")
        rc = run_materialize(repo, labels)
        if rc != 0:
            return rc

    if run_joern:
        rc = try_joern_export(
            repo,
            args.joern_exe,
            args.joern_script,
            args.java_dir,
            args.dot_dir,
        )
        if rc != 0:
            print(
                "\nJoern headless thất bại. Kiểm tra:\n"
                "  - joern --version (hoặc joern.bat --version)\n"
                "  - Windows WinError 193: dùng --joern-exe C:\\joern-cli\\joern.bat\n"
                "  - JAVA_OPTS=-Xmx14g (Windows: $env:JAVA_OPTS=\"-Xmx14g\")\n"
                "  - scripts/joern/joern_export_dots_template.sc khớp phiên bản Joern\n"
                "  - HUONG_DAN.md Bước 9.0b, 9.2c (fallback UI)\n"
                "\nNếu đã có *.dot, chạy lại chỉ convert:\n"
                f'  python scripts/joern/run_joern_pipeline.py --steps convert --skip-joern --dot-dir "{args.dot_dir}"'
            )
            return rc

    if "convert" in steps:
        n = count_dots(args.dot_dir)
        if n == 0:
            msg = (
                f"Không có file .dot trong {args.dot_dir}. "
                "Chạy pipeline đầy đủ (mặc định có bước joern) hoặc bỏ --skip-joern."
            )
            if args.require_dots:
                print(f"ERROR: {msg}")
                return 2
            print(f"WARN: {msg}")
            return 0
        if not args.manifest.is_file():
            print(f"ERROR: Thiếu manifest: {args.manifest}")
            return 2
        return run_convert(repo, args.dot_dir, args.manifest, args.cpg_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
