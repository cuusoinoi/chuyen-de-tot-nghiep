"""
Step 2.2: Filter SARD cases theo tập CWE mục tiêu.

Mặc định: **OWASP Top 10:2025 — A01–A05 (Java)** — `TARGET_CWES_OWASP2025_JAVA` trong `owasp2025_a01_a05_targets.py` (hiện lọc **merged_vuln ≥ 300** sau merge).
Preset cũ (14 lớp + malicious_code): `--preset legacy_14`.

Scans mọi manifest.sarif trong từng thư mục case dưới sard-data/, ghi:
  - metadata/sard_target_cases.csv
  - reports/sard_cwe_distribution.csv
  - reports/sard_manifest_errors.csv

Usage:
  python scripts/filter_all_cwes.py
  python scripts/filter_all_cwes.py --preset legacy_14
  python scripts/filter_all_cwes.py --sard_root /path/to/sard-data
"""

import json
import csv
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
    legacy_vuln_class_for_cwe,
    vuln_class_for_cwe,
    CWE_TO_OWASP_LEGACY,
)

# Mặc định: OWASP 2025 A01–A05 (Java). Dùng --preset legacy_14 cho đồ án 14 lớp cũ.


def _normalize_cwe_set(raw: set[str]) -> set[str]:
    out: set[str] = set()
    for x in raw:
        s = str(x).strip()
        if s.isdigit():
            out.add(str(int(s)))
        elif s.upper().startswith("CWE-"):
            tail = s[4:].strip()
            if tail.isdigit():
                out.add(str(int(tail)))
    return out


def _build_maps_for_preset(preset: str) -> tuple[set[str], dict[str, str], dict[str, str]]:
    if preset == "legacy_14":
        cwes = set(TARGET_CWES_LEGACY_14)
        c2c = {c: legacy_vuln_class_for_cwe(c) for c in cwes}
        c2o = {c: CWE_TO_OWASP_LEGACY.get(c, "?") for c in cwes}
        return cwes, c2c, c2o
    cwes = set(TARGET_CWES_OWASP2025_JAVA)
    c2c = {c: vuln_class_for_cwe(c) for c in cwes}
    c2o = {c: CWE_TO_OWASP_2025.get(c, "?") for c in cwes}
    return cwes, c2c, c2o


def parse_manifest(manifest_path: Path) -> dict | None:
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
        run = data["runs"][0]
        props = run["properties"]

        raw_cwe: set[str] = set()
        for tax in run.get("taxonomies", []):
            for taxon in tax.get("taxa", []):
                raw_cwe.add(str(taxon.get("id", "")))

        for result in run.get("results", []):
            for t in result.get("taxa", []):
                raw_cwe.add(str(t.get("id", "")))
            rule_id = result.get("ruleId", "")
            if rule_id.startswith("CWE-"):
                raw_cwe.add(rule_id.replace("CWE-", ""))

        cwe_ids = _normalize_cwe_set(raw_cwe)

        java_files = []
        for art in run.get("artifacts", []):
            uri = art.get("location", {}).get("uri", "")
            if uri.endswith(".java"):
                java_files.append(uri)

        return {
            "case_id": props.get("id", ""),
            "state": props.get("state", "unknown"),
            "language": props.get("language", ""),
            "description": props.get("description", ""),
            "cwe_ids": cwe_ids,
            "java_files": java_files,
        }
    except Exception:
        return None


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Filter SARD for target CWEs")
    parser.add_argument("--sard_root", type=Path, default=repo / "sard-data")
    parser.add_argument("--out_dir", type=Path, default=repo / "metadata")
    parser.add_argument("--report_dir", type=Path, default=repo / "reports")
    parser.add_argument(
        "--preset",
        choices=("owasp2025_a01_a05", "legacy_14"),
        default="owasp2025_a01_a05",
        help="owasp2025_a01_a05: đầy đủ A01–A05 (Java). legacy_14: 14 lớp đồ án cũ + malicious_code.",
    )
    args = parser.parse_args()

    TARGET_CWES, CWE_TO_CLASS, CWE_TO_OWASP = _build_maps_for_preset(args.preset)
    print(f"preset={args.preset}  |  target CWE count: {len(TARGET_CWES)}")

    sard_root = Path(args.sard_root)
    out_dir = Path(args.out_dir)
    report_dir = Path(args.report_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    errors = []
    total_cases = 0
    matched_count = 0
    non_java = 0
    cwe_counter = Counter()
    class_counter = Counter()

    for case_dir in sorted(sard_root.iterdir()):
        if not case_dir.is_dir():
            continue
        manifest = case_dir / "manifest.sarif"
        if not manifest.exists():
            continue

        total_cases += 1
        info = parse_manifest(manifest)

        if info is None:
            errors.append({"case_dir": case_dir.name, "error": "parse_failed"})
            continue

        if info["language"] != "java" and not info["java_files"]:
            non_java += 1
            continue

        matched_cwes = info["cwe_ids"] & set(TARGET_CWES)
        if not matched_cwes:
            continue

        vuln_classes = set()
        owasp_groups = set()
        for cwe in matched_cwes:
            cwe_counter[cwe] += 1
            cls = CWE_TO_CLASS.get(cwe, "unknown")
            vuln_classes.add(cls)
            class_counter[cls] += 1
            owasp_groups.add(CWE_TO_OWASP.get(cwe, "?"))

        matched_count += 1
        rows.append({
            "case_id": info["case_id"],
            "case_dir": case_dir.name,
            "case_path": str(case_dir),
            "all_cwe_ids": ";".join(sorted(info["cwe_ids"])),
            "matched_cwes": ";".join(sorted(matched_cwes)),
            "vuln_class": ";".join(sorted(vuln_classes)),
            "owasp_group": ";".join(sorted(owasp_groups)),
            "state": info["state"],
            "java_file_count": len(info["java_files"]),
        })

    # ── Write target cases CSV ──
    out_csv = out_dir / "sard_target_cases.csv"
    fieldnames = [
        "case_id", "case_dir", "case_path", "all_cwe_ids",
        "matched_cwes", "vuln_class", "owasp_group", "state",
        "java_file_count",
    ]
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ── Write errors CSV ──
    err_csv = report_dir / "sard_manifest_errors.csv"
    with open(err_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["case_dir", "error"])
        w.writeheader()
        for e in errors:
            w.writerow(e)

    # ── Write CWE distribution report ──
    dist_csv = report_dir / "sard_cwe_distribution.csv"
    with open(dist_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["cwe_id", "vuln_class", "owasp_group", "count"])
        for cwe, count in sorted(cwe_counter.items(), key=lambda x: -x[1]):
            w.writerow([
                f"CWE-{cwe}",
                CWE_TO_CLASS.get(cwe, "?"),
                CWE_TO_OWASP.get(cwe, "?"),
                count,
            ])
        w.writerow([])
        w.writerow(["--- BY CLASS ---", "", "", ""])
        for cls, count in sorted(class_counter.items(), key=lambda x: -x[1]):
            w.writerow(["", cls, "", count])

    # ── Summary ──
    print(f"Total SARD cases scanned:  {total_cases}")
    print(f"Non-Java cases skipped:    {non_java}")
    print(f"Parse errors:              {len(errors)}")
    print(f"Matched target CWE cases:  {matched_count}")
    print(f"Output:  {out_csv}")
    print(f"Dist:    {dist_csv}")
    print(f"Errors:  {err_csv}")
    print()
    print("=== CWE Distribution ===")
    for cwe, count in sorted(cwe_counter.items(), key=lambda x: -x[1]):
        cls = CWE_TO_CLASS.get(cwe, "?")
        print(f"  CWE-{cwe:>4s} ({cls:<24s}): {count:>5d}")
    print()
    print("=== By Vulnerability Class ===")
    for cls, count in sorted(class_counter.items(), key=lambda x: -x[1]):
        print(f"  {cls:<24s}: {count:>5d}")


if __name__ == "__main__":
    main()
