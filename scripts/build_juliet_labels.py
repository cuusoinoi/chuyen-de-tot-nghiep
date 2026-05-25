"""
Step 3: Build multi-class labels for Juliet Java 1.3.

Scans every target CWE directory in Juliet, extracts method-level
snippets from baseline files, and writes:
  - metadata/juliet_labels.csv
  - metadata/juliet_snippets/  (one .java per extracted method)

Usage:
  python scripts/build_juliet_labels.py
  python scripts/build_juliet_labels.py --juliet_root /path/to/.../testcases

Chỉ dùng **`data-juliet/Java/src/testcases`** (bắt buộc có thư mục `Java`), hoặc `--juliet_root`.
"""

import csv
import re
import argparse
import sys
from pathlib import Path
from collections import Counter

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from owasp2025_a01_a05_targets import (
    CWE_TO_OWASP_2025,
    TARGET_CWES_LEGACY_14,
    TARGET_CWES_OWASP2025_JAVA,
    build_class_to_id,
    build_class_to_id_legacy,
    legacy_vuln_class_for_cwe,
    vuln_class_for_cwe,
    CWE_TO_OWASP_LEGACY,
)


def _load_preset(preset: str) -> tuple[set[str], dict[str, int], object, object]:
    if preset == "legacy_14":
        return (
            set(TARGET_CWES_LEGACY_14),
            build_class_to_id_legacy(),
            legacy_vuln_class_for_cwe,
            lambda c: CWE_TO_OWASP_LEGACY.get(c, "?"),
        )
    return (
        set(TARGET_CWES_OWASP2025_JAVA),
        build_class_to_id(),
        vuln_class_for_cwe,
        lambda c: CWE_TO_OWASP_2025.get(c, "?"),
    )

SKIP_NAMES = {
    "AbstractTestCase.java", "AbstractTestCaseBase.java",
    "AbstractTestCaseBadOnly.java", "AbstractTestCaseGoodOnly.java",
    "IO.java", "Main.java",
}
SKIP_DIRS = {"testcasesupport", "common", "antbuild"}

INTER_CLASS_RE = re.compile(r"_\d{2}[a-z]\.java$", re.IGNORECASE)
BASELINE_RE = re.compile(r"_(\d{2})\.java$")
CWE_DIR_RE = re.compile(r"^CWE(\d+)_")

GOOD_METHODS = [
    "good", "good1", "good2", "good3",
    "goodG2B", "goodG2B1", "goodG2B2",
    "goodB2G", "goodB2G1", "goodB2G2",
]


def extract_method(source: str, method_name: str) -> str | None:
    pat = re.compile(
        rf"(?:public|private|protected)\s+void\s+{re.escape(method_name)}\s*\("
        rf"[^)]*\)\s*(?:throws\s+[^{{]+\s*)?\{{",
        re.MULTILINE | re.DOTALL,
    )
    m = pat.search(source)
    if not m:
        return None
    brace_open = source.find("{", m.start())
    if brace_open < 0:
        return None
    depth = 0
    for i in range(brace_open, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[m.start(): i + 1].strip()
    return None


def group_id_from_file(cwe_num: str, fname: str) -> str:
    base = re.sub(r"_\d{2}[a-z]?\.java$", "", fname, flags=re.IGNORECASE)
    return f"juliet_CWE{cwe_num}_{base}"


def default_juliet_testcases(repo: Path) -> Path:
    """`data-juliet/Java/src/testcases` (duy nhất)."""
    return repo / "data-juliet" / "Java" / "src" / "testcases"


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build Juliet multi-class labels")
    parser.add_argument(
        "--juliet_root",
        type=Path,
        default=None,
        help="Thư mục chứa các folder CWE*_ (mặc định: data-juliet/Java/src/testcases)",
    )
    parser.add_argument(
        "--snippet_dir",
        type=Path,
        default=repo / "metadata" / "juliet_snippets",
    )
    parser.add_argument("--out_dir", type=Path, default=repo / "metadata")
    parser.add_argument(
        "--preset",
        choices=("owasp2025_a01_a05", "legacy_14"),
        default="owasp2025_a01_a05",
        help="Khớp với scripts/filter_all_cwes.py --preset.",
    )
    args = parser.parse_args()

    TARGET_CWES, CLASS_TO_ID, vuln_class_fn, owasp_fn = _load_preset(args.preset)
    print(f"preset={args.preset}  |  target CWE dirs: {len(TARGET_CWES)} distinct CWEs")

    juliet_root = Path(args.juliet_root) if args.juliet_root is not None else default_juliet_testcases(repo)
    print(f"Juliet root: {juliet_root} (exists={juliet_root.is_dir()})")
    if not juliet_root.is_dir():
        print(
            f"Lỗi: không có thư mục {juliet_root}. "
            "Đặt Juliet Java 1.3 tại data-juliet/Java/src/testcases hoặc truyền --juliet_root.",
            file=sys.stderr,
        )
        raise SystemExit(1)
    snippet_dir = Path(args.snippet_dir)
    out_dir = Path(args.out_dir)
    snippet_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    sample_counter = 0
    stats = {
        "skipped_inter": 0,
        "skipped_support": 0,
        "skipped_no_target": 0,
    }
    class_counter = Counter()

    # Find all CWE directories that match our targets
    target_dirs = []
    for d in sorted(juliet_root.iterdir()):
        if not d.is_dir():
            continue
        m = CWE_DIR_RE.match(d.name)
        if not m:
            continue
        cwe_num = str(int(m.group(1)))
        if cwe_num in TARGET_CWES:
            target_dirs.append((d, cwe_num))

    print(f"Found {len(target_dirs)} target CWE directories in Juliet")
    for d, cwe in target_dirs:
        print(f"  {d.name} -> CWE-{cwe} ({vuln_class_fn(cwe)})")
    print()

    for cwe_dir, cwe_num in target_dirs:
        vuln_class = vuln_class_fn(cwe_num)
        owasp = owasp_fn(cwe_num)
        dir_file_count = 0

        for java_file in sorted(cwe_dir.rglob("*.java")):
            rel = java_file.relative_to(juliet_root)

            if java_file.name in SKIP_NAMES:
                stats["skipped_support"] += 1
                continue
            if any(d in SKIP_DIRS for d in rel.parts):
                stats["skipped_support"] += 1
                continue

            if INTER_CLASS_RE.search(java_file.name):
                stats["skipped_inter"] += 1
                continue

            gid = group_id_from_file(cwe_num, java_file.stem)

            if BASELINE_RE.search(java_file.name):
                try:
                    source = java_file.read_text(encoding="utf-8", errors="ignore")
                except Exception:
                    continue

                # Extract bad() -> vuln_class
                bad_body = extract_method(source, "bad")
                if bad_body:
                    sample_counter += 1
                    sid = f"juliet_{sample_counter:06d}"
                    snip_fname = f"{java_file.stem}_bad.java"
                    snip_path = snippet_dir / snip_fname
                    snip_path.write_text(bad_body, encoding="utf-8")

                    rows.append({
                        "sample_id": sid,
                        "source": "juliet",
                        "file_path": str(java_file),
                        "unit": "method",
                        "method_name": "bad",
                        "snippet_path": str(snip_path),
                        "label_str": vuln_class,
                        "label_id": CLASS_TO_ID[vuln_class],
                        "cwe_id": f"CWE-{cwe_num}",
                        "vuln_class": vuln_class,
                        "owasp_group": owasp,
                        "group_id": gid,
                    })
                    class_counter[vuln_class] += 1
                    dir_file_count += 1

                # Extract good*() -> safe
                for mname in GOOD_METHODS:
                    body = extract_method(source, mname)
                    if body is None:
                        continue
                    sample_counter += 1
                    sid = f"juliet_{sample_counter:06d}"
                    snip_fname = f"{java_file.stem}_{mname}.java"
                    snip_path = snippet_dir / snip_fname
                    snip_path.write_text(body, encoding="utf-8")

                    rows.append({
                        "sample_id": sid,
                        "source": "juliet",
                        "file_path": str(java_file),
                        "unit": "method",
                        "method_name": mname,
                        "snippet_path": str(snip_path),
                        "label_str": "safe",
                        "label_id": CLASS_TO_ID["safe"],
                        "cwe_id": f"CWE-{cwe_num}",
                        "vuln_class": "safe",
                        "owasp_group": owasp,
                        "group_id": gid,
                    })
                    class_counter["safe"] += 1
                    dir_file_count += 1
            else:
                # Non-baseline, non-inter-class files -> whole file as vuln
                sample_counter += 1
                sid = f"juliet_{sample_counter:06d}"
                rows.append({
                    "sample_id": sid,
                    "source": "juliet",
                    "file_path": str(java_file),
                    "unit": "file",
                    "method_name": "",
                    "snippet_path": "",
                    "label_str": vuln_class,
                    "label_id": CLASS_TO_ID[vuln_class],
                    "cwe_id": f"CWE-{cwe_num}",
                    "vuln_class": vuln_class,
                    "owasp_group": owasp,
                    "group_id": gid,
                })
                class_counter[vuln_class] += 1
                dir_file_count += 1

        print(f"  {cwe_dir.name}: {dir_file_count} samples")

    # ── Write CSV ──
    out_csv = out_dir / "juliet_labels.csv"
    fieldnames = [
        "sample_id", "source", "file_path", "unit", "method_name",
        "snippet_path", "label_str", "label_id", "cwe_id",
        "vuln_class", "owasp_group", "group_id",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ── Summary ──
    print(f"\n{'='*50}")
    print(f"Total samples: {len(rows)}")
    print(f"Skipped inter-class helpers: {stats['skipped_inter']}")
    print(f"Skipped support files: {stats['skipped_support']}")
    print(f"\n=== By vuln_class ===")
    for cls, count in sorted(class_counter.items(), key=lambda x: -x[1]):
        lid = CLASS_TO_ID.get(cls, "?")
        print(f"  [{lid:>2}] {cls:<24s}: {count:>5d}")
    print(f"\nOutput: {out_csv}")
    print(f"Snippets: {snippet_dir}")


if __name__ == "__main__":
    main()
