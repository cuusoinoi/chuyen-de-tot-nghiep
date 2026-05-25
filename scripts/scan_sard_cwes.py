"""Quick scan: what CWEs exist in SARD data?"""
import json
from pathlib import Path
from collections import Counter

sard_dir = Path(r"D:\Chuyen de tot nghiep\sard-data")
cwe_counts = Counter()
scanned = 0

for d in sorted(sard_dir.iterdir()):
    if not d.is_dir():
        continue
    manifest = d / "manifest.sarif"
    if not manifest.exists():
        continue
    scanned += 1
    try:
        data = json.loads(manifest.read_text(encoding="utf-8", errors="ignore"))
        cwes_found = set()
        for run in data.get("runs", []):
            # Method 1: taxonomies
            for tax in run.get("taxonomies", []):
                for t in tax.get("taxa", []):
                    tid = t.get("id", "")
                    if tid.isdigit():
                        cwes_found.add(f"CWE-{tid}")
            # Method 2: results -> taxa
            for result in run.get("results", []):
                for t in result.get("taxa", []):
                    tid = t.get("id", "")
                    if tid.isdigit():
                        cwes_found.add(f"CWE-{tid}")
            # Method 3: properties
            props = run.get("properties", {})
            for k, v in props.items():
                if "cwe" in k.lower() and isinstance(v, list):
                    for item in v:
                        if isinstance(item, str) and item.isdigit():
                            cwes_found.add(f"CWE-{item}")
        for cwe in cwes_found:
            cwe_counts[cwe] += 1
    except Exception:
        pass

    if scanned % 5000 == 0:
        print(f"  Scanned {scanned}...")

print(f"\nScanned {scanned} SARD cases")
print(f"Unique CWEs found: {len(cwe_counts)}")
print()

if not cwe_counts:
    # Debug: show raw structure of first manifest
    for d in sorted(sard_dir.iterdir()):
        manifest = d / "manifest.sarif"
        if manifest.exists():
            data = json.loads(manifest.read_text(encoding="utf-8", errors="ignore"))
            print(f"DEBUG - Sample manifest ({d.name}):")
            print(json.dumps(data, indent=2)[:2000])
            break
else:
    for cwe, count in cwe_counts.most_common(50):
        print(f"  {cwe:12s} -> {count} cases")
