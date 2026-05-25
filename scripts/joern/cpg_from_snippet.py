"""
Tạo CPG JSON cho **một** đoạn mã Java (demo / predict Fusion) — Joern headless, không UI.

Luồng: materialize .java → Joern --script → .dot → JSON (cùng schema train).

Usage:
  python scripts/joern/cpg_from_snippet.py --code_file sample.java --sample_id demo_001
  python scripts/joern/cpg_from_snippet.py --code_text "void f(){}" --out data/interim/cpg/demo_001.json

Cần: `joern` trên PATH (hoặc --joern-exe), JDK, script .sc khớp phiên bản Joern.
"""

from __future__ import annotations

import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
_GRAPH = _REPO / "src" / "graph"
if str(_GRAPH) not in sys.path:
    sys.path.insert(0, str(_GRAPH))

import code_pipeline  # noqa: E402

# Reuse headless + convert từ pipeline chính
_SCRIPTS_JOERN = Path(__file__).resolve().parent
if str(_SCRIPTS_JOERN) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_JOERN))

from run_joern_pipeline import run_convert, try_joern_export  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description="CPG JSON từ một snippet Java (Joern headless)")
    p.add_argument("--code_file", type=Path, help="File .java hoặc snippet")
    p.add_argument("--code_text", help="Mã Java inline (thay --code_file)")
    p.add_argument(
        "--sample_id",
        default="demo_snippet",
        help="sample_id cho tên file và JSON đầu ra",
    )
    p.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Đường dẫn JSON (mặc định: data/interim/cpg/<sample_id>.json)",
    )
    p.add_argument("--joern-exe", default="joern")
    p.add_argument(
        "--joern-script",
        type=Path,
        default=_REPO / "scripts" / "joern" / "joern_export_dots_template.sc",
    )
    p.add_argument(
        "--work_dir",
        type=Path,
        default=None,
        help="Thư mục tạm (mặc định: temp); giữ lại nếu --keep-work",
    )
    p.add_argument("--keep-work", action="store_true", help="Không xóa thư mục tạm sau khi xong")
    args = p.parse_args()

    if not args.code_file and not args.code_text:
        p.error("Cần --code_file hoặc --code_text")
    if args.code_file and args.code_text:
        p.error("Chỉ dùng một trong --code_file hoặc --code_text")

    if args.code_file:
        code = args.code_file.read_text(encoding="utf-8", errors="ignore")
    else:
        code = args.code_text or ""

    sample_id = args.sample_id.strip()
    out_json = args.out or (_REPO / "data" / "interim" / "cpg" / f"{sample_id}.json")
    out_json = out_json.resolve()
    out_json.parent.mkdir(parents=True, exist_ok=True)

    cleanup = False
    if args.work_dir:
        work = args.work_dir.resolve()
        work.mkdir(parents=True, exist_ok=True)
    else:
        work = Path(tempfile.mkdtemp(prefix="joern_infer_"))
        cleanup = not args.keep_work

    java_dir = work / "java"
    dot_dir = work / "dots"
    java_dir.mkdir(parents=True, exist_ok=True)
    dot_dir.mkdir(parents=True, exist_ok=True)

    java_stem = f"_Joern_{sample_id}"
    java_name = f"{java_stem}.java"
    java_path = java_dir / java_name
    if code_pipeline.looks_like_java_compilation_unit(code):
        java_body = code_pipeline.materialize_java_file_unit(code)
        print("[1/3] Materialize: giu nguyen compilation unit (file)")
    else:
        java_body = code_pipeline.materialize_java_unit(sample_id, code)
        print("[1/3] Materialize: wrap snippet trong class _Joern_*")
    java_path.write_text(java_body, encoding="utf-8")

    manifest = work / "joern_manifest.csv"
    with open(manifest, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_id", "java_path", "java_stem"])
        w.writerow([sample_id, str(java_path), java_stem])

    print(f"[1/3] Wrote {java_path}")
    joern_project = f"INFER_{sample_id}".replace("-", "_")[:64]
    rc = try_joern_export(
        _REPO,
        args.joern_exe,
        args.joern_script,
        java_dir,
        dot_dir,
        joern_cwd=work,
        joern_project=joern_project,
    )
    if rc != 0:
        print(
            "Joern headless that bai (exit %s). Kiem tra: joern tren PATH, JAVA_OPTS, script .sc.\n"
            "Xem HUONG_DAN.md Buoc 9. Hoac upload CPG JSON co san (tat Joern trong demo)."
            % rc,
            file=sys.stderr,
        )
        if cleanup:
            shutil.rmtree(work, ignore_errors=True)
        return rc

    dot_file = dot_dir / f"{java_stem}.dot"
    if not dot_file.is_file():
        print(f"ERROR: Không có {dot_file} sau Joern (xem log skip ở trên).", file=sys.stderr)
        if cleanup:
            shutil.rmtree(work, ignore_errors=True)
        return 2

    print(f"[2/3] DOT: {dot_file}")
    rc = run_convert(_REPO, dot_dir, manifest, out_json.parent)
    if rc != 0:
        if cleanup:
            shutil.rmtree(work, ignore_errors=True)
        return rc

    if not out_json.is_file():
        print(f"ERROR: Không tạo được {out_json}", file=sys.stderr)
        if cleanup:
            shutil.rmtree(work, ignore_errors=True)
        return 2

    print(f"[3/3] CPG JSON: {out_json}")
    if cleanup:
        shutil.rmtree(work, ignore_errors=True)
    elif args.keep_work:
        print(f"Work dir: {work}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
