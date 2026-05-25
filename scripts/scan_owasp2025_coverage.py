"""
Đếm coverage OWASP Top 10:2025 (A01–A05, Java) trên SARD và Juliet.

- SARD **case**: số **case** Java có CWE đó trong manifest (`sard_java_cases`).
- SARD **mẫu** (safe / vuln): đọc `metadata/sard_labels.csv` sau bước 4 — cùng logic `label_id`/`label_str`
  như pipeline; nếu chưa có file thì các cột mẫu SARD = 0.
- Juliet: số **mẫu** như build_juliet_labels, chia vuln / safe / tổng.

Output: reports/owasp2025_cwe_coverage.csv (+ in stdout)

Usage:
  python scripts/scan_owasp2025_coverage.py
  python scripts/scan_owasp2025_coverage.py --sard_root /path/to/sard-data \\
      --juliet_root /path/to/data-juliet/Java/src/testcases
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from owasp2025_a01_a05_targets import (
    CWE_TO_OWASP_2025,
    TARGET_CWES_OWASP2025_JAVA,
    vuln_class_for_cwe,
)


def default_juliet_testcases(repo: Path) -> Path:
    return repo / "data-juliet" / "Java" / "src" / "testcases"

# ── SARD manifest (cùng logic filter_all_cwes.parse_manifest) ──────


def parse_manifest(manifest_path: Path) -> dict | None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
        run = data["runs"][0]
        props = run["properties"]

        cwe_ids: set[str] = set()
        for tax in run.get("taxonomies", []):
            for taxon in tax.get("taxa", []):
                tid = str(taxon.get("id", ""))
                if tid.isdigit():
                    cwe_ids.add(str(int(tid)))

        for result in run.get("results", []):
            for t in result.get("taxa", []):
                tid = str(t.get("id", ""))
                if tid.isdigit():
                    cwe_ids.add(str(int(tid)))
            rule_id = result.get("ruleId", "")
            if rule_id.startswith("CWE-"):
                tail = rule_id.replace("CWE-", "")
                if tail.isdigit():
                    cwe_ids.add(str(int(tail)))

        java_files = []
        for art in run.get("artifacts", []):
            uri = art.get("location", {}).get("uri", "")
            if uri.endswith(".java"):
                java_files.append(uri)

        return {
            "case_id": props.get("id", ""),
            "state": props.get("state", "unknown"),
            "language": props.get("language", ""),
            "cwe_ids": cwe_ids,
            "java_files": java_files,
        }
    except Exception:
        return None


# ── Juliet (cùng tinh thần build_juliet_labels) ─────────────────────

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


def scan_juliet(
    juliet_root: Path,
    target_cwes: set[str],
) -> tuple[dict[str, dict[str, int]], int]:
    """
    Trả về (per_cwe_stats, dirs_matched).
    Mỗi cwe: vuln, safe, total.
    """
    per_cwe: dict[str, dict[str, int]] = defaultdict(
        lambda: {"juliet_vuln": 0, "juliet_safe": 0, "juliet_total": 0}
    )
    dirs_matched = 0

    if not juliet_root.is_dir():
        return dict(per_cwe), 0

    target_dirs: list[tuple[Path, str]] = []
    for d in sorted(juliet_root.iterdir()):
        if not d.is_dir():
            continue
        m = CWE_DIR_RE.match(d.name)
        if not m:
            continue
        cwe_num = str(int(m.group(1)))
        if cwe_num in target_cwes:
            target_dirs.append((d, cwe_num))
            dirs_matched += 1

    for cwe_dir, cwe_num in target_dirs:
        st = per_cwe[cwe_num]
        for java_file in sorted(cwe_dir.rglob("*.java")):
            rel = java_file.relative_to(juliet_root)
            if java_file.name in SKIP_NAMES:
                continue
            if any(x in SKIP_DIRS for x in rel.parts):
                continue
            if INTER_CLASS_RE.search(java_file.name):
                continue

            if BASELINE_RE.search(java_file.name):
                try:
                    source = java_file.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                if extract_method(source, "bad"):
                    st["juliet_vuln"] += 1
                    st["juliet_total"] += 1
                for mname in GOOD_METHODS:
                    if extract_method(source, mname):
                        st["juliet_safe"] += 1
                        st["juliet_total"] += 1
            else:
                st["juliet_vuln"] += 1
                st["juliet_total"] += 1

    return dict(per_cwe), dirs_matched


def scan_sard(sard_root: Path, target_cwes: set[str]) -> tuple[Counter[str], int, int]:
    """Đếm số case Java có từng CWE; trả về (counter, total_cases, java_cases)."""
    cwe_case_hits = Counter()
    total_cases = 0
    java_cases = 0

    if not sard_root.is_dir():
        return cwe_case_hits, 0, 0

    for case_dir in sorted(sard_root.iterdir()):
        if not case_dir.is_dir():
            continue
        manifest = case_dir / "manifest.sarif"
        if not manifest.exists():
            continue
        total_cases += 1
        info = parse_manifest(manifest)
        if info is None:
            continue
        if info["language"] != "java" and not info["java_files"]:
            continue
        java_cases += 1
        matched = info["cwe_ids"] & target_cwes
        for c in matched:
            cwe_case_hits[c] += 1

    return cwe_case_hits, total_cases, java_cases


def _normalize_cwe_key(raw: str) -> str | None:
    s = (raw or "").strip().upper()
    if s.startswith("CWE-"):
        s = s[4:].strip()
    if not s.isdigit():
        return None
    return str(int(s))


def aggregate_sard_labels_by_cwe(
    labels_csv: Path,
    target_cwes: set[str],
) -> dict[str, dict[str, int]]:
    """Đếm mẫu SARD theo CWE: safe (label_id==0 / label_str safe) vs vuln."""
    per: dict[str, dict[str, int]] = defaultdict(
        lambda: {"sard_vuln_samples": 0, "sard_safe_samples": 0, "sard_total_samples": 0}
    )
    if not labels_csv.is_file():
        return {}
    with open(labels_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            cwe = _normalize_cwe_key(row.get("cwe_id", ""))
            if cwe is None or cwe not in target_cwes:
                continue
            st = per[cwe]
            try:
                lid = int(str(row.get("label_id", "")).strip())
            except ValueError:
                lid = -1
            lstr = (row.get("label_str") or "").strip().lower()
            is_safe = lid == 0 or lstr == "safe"
            if is_safe:
                st["sard_safe_samples"] += 1
            else:
                st["sard_vuln_samples"] += 1
            st["sard_total_samples"] += 1
    return dict(per)


def main() -> None:
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="OWASP 2025 A01-A05 CWE coverage (SARD + Juliet)")
    parser.add_argument("--sard_root", type=Path, default=repo / "sard-data")
    parser.add_argument(
        "--juliet_root",
        type=Path,
        default=None,
        help="Mặc định: data-juliet/Java/src/testcases",
    )
    parser.add_argument("--report_dir", type=Path, default=repo / "reports")
    parser.add_argument(
        "--sard_labels",
        type=Path,
        default=repo / "metadata" / "sard_labels.csv",
        help="Sau bước 4: để có cột mẫu SARD safe/vuln; mặc định metadata/sard_labels.csv",
    )
    args = parser.parse_args()

    target = set(TARGET_CWES_OWASP2025_JAVA)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    juliet_root = args.juliet_root if args.juliet_root is not None else default_juliet_testcases(repo)
    if not Path(juliet_root).is_dir():
        print(
            f"Lỗi: không có thư mục {juliet_root}. "
            "Đặt Juliet tại data-juliet/Java/src/testcases hoặc truyền --juliet_root.",
            file=sys.stderr,
        )
        raise SystemExit(1)

    sard_counts, sard_total, sard_java = scan_sard(Path(args.sard_root), target)
    juliet_per_cwe, juliet_dirs = scan_juliet(Path(juliet_root), target)
    sard_lab = aggregate_sard_labels_by_cwe(Path(args.sard_labels), target)

    rows = []
    for cwe in sorted(target, key=lambda x: int(x)):
        owasp = CWE_TO_OWASP_2025.get(cwe, "")
        vcls = vuln_class_for_cwe(cwe)
        j = juliet_per_cwe.get(cwe, {"juliet_vuln": 0, "juliet_safe": 0, "juliet_total": 0})
        sl = sard_lab.get(
            cwe,
            {"sard_vuln_samples": 0, "sard_safe_samples": 0, "sard_total_samples": 0},
        )
        sard_n = sard_counts.get(cwe, 0)
        jtot = j["juliet_total"]
        stot = sl["sard_total_samples"]
        if sard_n == 0 and jtot == 0 and stot == 0:
            continue
        rows.append({
            "cwe_id": f"CWE-{cwe}",
            "cwe_num": cwe,
            "owasp_2025": owasp,
            "vuln_class": vcls,
            "sard_java_cases": sard_n,
            "sard_vuln_samples": sl["sard_vuln_samples"],
            "sard_safe_samples": sl["sard_safe_samples"],
            "sard_total_samples": stot,
            "juliet_vuln_samples": j["juliet_vuln"],
            "juliet_safe_samples": j["juliet_safe"],
            "juliet_total_samples": jtot,
        })

    out_csv = report_dir / "owasp2025_cwe_coverage.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "cwe_id", "cwe_num", "owasp_2025", "vuln_class",
                "sard_java_cases",
                "sard_vuln_samples", "sard_safe_samples", "sard_total_samples",
                "juliet_vuln_samples", "juliet_safe_samples", "juliet_total_samples",
            ],
        )
        w.writeheader()
        w.writerows(rows)

    print(f"SARD root: {args.sard_root} (exists={args.sard_root.exists()})")
    print(f"  Total case dirs with manifest: {sard_total}")
    print(f"  Java cases (language or .java artifacts): {sard_java}")
    lab_path = Path(args.sard_labels)
    if sard_lab:
        tot_v = sum(x["sard_vuln_samples"] for x in sard_lab.values())
        tot_s = sum(x["sard_safe_samples"] for x in sard_lab.values())
        print(f"  SARD labels: {lab_path}  →  vuln={tot_v}  safe={tot_s}  total={tot_v + tot_s}")
    else:
        print(f"  SARD labels: (không dùng) {lab_path} exists={lab_path.is_file()}")
    print(f"Juliet root: {juliet_root} (exists={juliet_root.exists()})")
    print(f"  CWE directories matching target: {juliet_dirs}")
    print(f"Target CWE count (preset): {len(target)}  |  rows in report (có dữ liệu): {len(rows)}")
    print(f"\nWritten: {out_csv}\n")

    with_sard = sum(1 for r in rows if int(r["sard_java_cases"]) > 0)
    with_juliet = sum(1 for r in rows if int(r["juliet_total_samples"]) > 0)
    print(f"CWE with at least 1 SARD Java case: {with_sard} / {len(rows)}")
    print(f"CWE with at least 1 Juliet sample:   {with_juliet} / {len(rows)}")
    print("\nTop 15 by SARD cases:")
    for r in sorted(rows, key=lambda x: -int(x["sard_java_cases"]))[:15]:
        if int(r["sard_java_cases"]) == 0:
            break
        print(
            f"  {r['cwe_id']:<10} {r['owasp_2025']:<10} cases={r['sard_java_cases']:<6} "
            f"samples vuln/safe={r['sard_vuln_samples']}/{r['sard_safe_samples']} "
            f"Juliet={r['juliet_total_samples']}"
        )
    print("\nTop 15 by Juliet total samples:")
    for r in sorted(rows, key=lambda x: -int(x["juliet_total_samples"]))[:15]:
        if int(r["juliet_total_samples"]) == 0:
            break
        print(
            f"  {r['cwe_id']:<10} {r['owasp_2025']:<10} Juliet={r['juliet_total_samples']:<6} "
            f"(vuln={r['juliet_vuln_samples']} safe={r['juliet_safe_samples']}) "
            f"SARD cases={r['sard_java_cases']}"
        )


if __name__ == "__main__":
    main()
