"""
Step 4: Build multi-class labels for SARD.

Reads sard_target_cases.csv (from step 2), opens each case's
manifest.sarif, assigns labels based on state + CWE, and writes:
  - metadata/sard_labels.csv
  - metadata/sard_snippets/  (method-level snippets for mixed cases)

Usage:
  python scripts/build_sard_labels.py
"""

import csv
import json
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
    build_class_to_id,
    build_class_to_id_legacy,
    legacy_vuln_class_for_cwe,
    vuln_class_for_cwe,
    CWE_TO_OWASP_LEGACY,
)


def _load_preset(preset: str) -> tuple[dict[str, int], object, object]:
    if preset == "legacy_14":
        return (
            build_class_to_id_legacy(),
            legacy_vuln_class_for_cwe,
            lambda c: CWE_TO_OWASP_LEGACY.get(c, "?"),
        )
    return (
        build_class_to_id(),
        vuln_class_for_cwe,
        lambda c: CWE_TO_OWASP_2025.get(c, "?"),
    )

SUPPORT_NAMES = {
    "AbstractTestCase.java", "AbstractTestCaseBase.java",
    "AbstractTestCaseBadOnly.java", "AbstractTestCaseGoodOnly.java",
    "IO.java", "Main.java",
}
SUPPORT_DIRS = {"testcasesupport", "common"}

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


def is_support_file(uri: str) -> bool:
    parts = uri.replace("\\", "/").split("/")
    fname = parts[-1] if parts else ""
    if fname in SUPPORT_NAMES:
        return True
    return any(d in SUPPORT_DIRS for d in parts)


def main():
    repo = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Build SARD multi-class labels")
    parser.add_argument(
        "--cases_csv",
        type=Path,
        default=repo / "metadata" / "sard_target_cases.csv",
    )
    parser.add_argument("--sard_root", type=Path, default=repo / "sard-data")
    parser.add_argument(
        "--snippet_dir",
        type=Path,
        default=repo / "metadata" / "sard_snippets",
    )
    parser.add_argument("--out_dir", type=Path, default=repo / "metadata")
    parser.add_argument(
        "--preset",
        choices=("owasp2025_a01_a05", "legacy_14"),
        default="owasp2025_a01_a05",
        help="Khớp với filter_all_cwes.py --preset (sard_target_cases phải cùng preset).",
    )
    args = parser.parse_args()

    CLASS_TO_ID, vuln_class_fn, owasp_fn = _load_preset(args.preset)
    print(f"preset={args.preset}  |  num_classes (incl. safe): {len(CLASS_TO_ID)}")

    cases_csv = Path(args.cases_csv)
    sard_root = Path(args.sard_root)
    snippet_dir = Path(args.snippet_dir)
    out_dir = Path(args.out_dir)
    snippet_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(cases_csv, encoding="utf-8") as f:
        cases = list(csv.DictReader(f))

    print(f"SARD target cases to label: {len(cases)}")

    rows = []
    sample_counter = 0
    parse_errors = 0
    class_counter = Counter()

    for case in cases:
        case_dir = Path(case["case_path"])
        manifest_path = case_dir / "manifest.sarif"
        if not manifest_path.exists():
            parse_errors += 1
            continue

        try:
            data = json.loads(manifest_path.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            parse_errors += 1
            continue

        run = data["runs"][0]
        state = run["properties"].get("state", "unknown")
        case_id = str(run["properties"].get("id", case["case_id"]))

        matched_cwes = [c for c in case["matched_cwes"].split(";") if c.strip()]
        primary_raw = matched_cwes[0]
        primary_cwe = str(int(primary_raw)) if primary_raw.isdigit() else primary_raw
        vuln_class = vuln_class_fn(primary_cwe)
        owasp = owasp_fn(primary_cwe)
        cwe_str = ";".join(
            f"CWE-{str(int(c))}" if str(c).isdigit() else c for c in matched_cwes
        )
        gid = f"sard_{case_id}"

        # Flaw locations (for mixed cases)
        flaw_uris = set()
        for result in run.get("results", []):
            for loc in result.get("locations", []):
                uri = (loc.get("physicalLocation", {})
                       .get("artifactLocation", {})
                       .get("uri", ""))
                if uri:
                    flaw_uris.add(uri)

        # Java files (skip support)
        java_files = []
        for art in run.get("artifacts", []):
            uri = art.get("location", {}).get("uri", "")
            if uri.endswith(".java") and not is_support_file(uri):
                java_files.append(uri)

        for uri in java_files:
            uri_norm = uri.replace("\\", "/").lstrip("/")
            full_path = case_dir / uri_norm
            if not full_path.exists():
                continue

            if state == "bad":
                sample_counter += 1
                rows.append({
                    "sample_id": f"sard_{sample_counter:06d}",
                    "source": "sard",
                    "file_path": str(full_path),
                    "unit": "file",
                    "method_name": "",
                    "snippet_path": "",
                    "label_str": vuln_class,
                    "label_id": CLASS_TO_ID.get(vuln_class, -1),
                    "cwe_id": cwe_str,
                    "vuln_class": vuln_class,
                    "owasp_group": owasp,
                    "group_id": gid,
                })
                class_counter[vuln_class] += 1

            elif state == "good":
                sample_counter += 1
                rows.append({
                    "sample_id": f"sard_{sample_counter:06d}",
                    "source": "sard",
                    "file_path": str(full_path),
                    "unit": "file",
                    "method_name": "",
                    "snippet_path": "",
                    "label_str": "safe",
                    "label_id": CLASS_TO_ID["safe"],
                    "cwe_id": cwe_str,
                    "vuln_class": "safe",
                    "owasp_group": owasp,
                    "group_id": gid,
                })
                class_counter["safe"] += 1

            elif state == "mixed":
                if uri in flaw_uris:
                    try:
                        source = full_path.read_text(encoding="utf-8", errors="ignore")
                    except Exception:
                        continue

                    bad_body = extract_method(source, "bad")
                    has_methods = False

                    # Extract good methods -> safe
                    for mname in GOOD_METHODS:
                        body = extract_method(source, mname)
                        if body is None:
                            continue
                        has_methods = True
                        sample_counter += 1
                        sid = f"sard_{sample_counter:06d}"
                        snip_fname = f"sard_{case_id}_{full_path.stem}_{mname}.java"
                        snip_path = snippet_dir / snip_fname
                        snip_path.write_text(body, encoding="utf-8")
                        rows.append({
                            "sample_id": sid,
                            "source": "sard",
                            "file_path": str(full_path),
                            "unit": "method",
                            "method_name": mname,
                            "snippet_path": str(snip_path),
                            "label_str": "safe",
                            "label_id": CLASS_TO_ID["safe"],
                            "cwe_id": cwe_str,
                            "vuln_class": "safe",
                            "owasp_group": owasp,
                            "group_id": gid,
                        })
                        class_counter["safe"] += 1

                    # Extract bad method -> vuln_class
                    if bad_body:
                        has_methods = True
                        sample_counter += 1
                        sid = f"sard_{sample_counter:06d}"
                        snip_fname = f"sard_{case_id}_{full_path.stem}_bad.java"
                        snip_path = snippet_dir / snip_fname
                        snip_path.write_text(bad_body, encoding="utf-8")
                        rows.append({
                            "sample_id": sid,
                            "source": "sard",
                            "file_path": str(full_path),
                            "unit": "method",
                            "method_name": "bad",
                            "snippet_path": str(snip_path),
                            "label_str": vuln_class,
                            "label_id": CLASS_TO_ID.get(vuln_class, -1),
                            "cwe_id": cwe_str,
                            "vuln_class": vuln_class,
                            "owasp_group": owasp,
                            "group_id": gid,
                        })
                        class_counter[vuln_class] += 1

                    # Fallback: no methods extracted -> whole file as vuln
                    if not has_methods:
                        sample_counter += 1
                        rows.append({
                            "sample_id": f"sard_{sample_counter:06d}",
                            "source": "sard",
                            "file_path": str(full_path),
                            "unit": "file",
                            "method_name": "",
                            "snippet_path": "",
                            "label_str": vuln_class,
                            "label_id": CLASS_TO_ID.get(vuln_class, -1),
                            "cwe_id": cwe_str,
                            "vuln_class": vuln_class,
                            "owasp_group": owasp,
                            "group_id": gid,
                        })
                        class_counter[vuln_class] += 1
                else:
                    # File not in flaw locations -> safe
                    sample_counter += 1
                    rows.append({
                        "sample_id": f"sard_{sample_counter:06d}",
                        "source": "sard",
                        "file_path": str(full_path),
                        "unit": "file",
                        "method_name": "",
                        "snippet_path": "",
                        "label_str": "safe",
                        "label_id": CLASS_TO_ID["safe"],
                        "cwe_id": cwe_str,
                        "vuln_class": "safe",
                        "owasp_group": owasp,
                        "group_id": gid,
                    })
                    class_counter["safe"] += 1

    # ── Write CSV ──
    out_csv = out_dir / "sard_labels.csv"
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
    print(f"Total SARD samples: {len(rows)}")
    print(f"Parse errors: {parse_errors}")
    print(f"\n=== By vuln_class ===")
    for cls, count in sorted(class_counter.items(), key=lambda x: -x[1]):
        lid = CLASS_TO_ID.get(cls, "?")
        print(f"  [{lid:>2}] {cls:<24s}: {count:>5d}")
    print(f"\nOutput: {out_csv}")
    print(f"Snippets: {snippet_dir}")


if __name__ == "__main__":
    main()
