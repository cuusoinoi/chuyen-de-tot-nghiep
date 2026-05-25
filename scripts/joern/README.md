# Joern → CPG JSON

Hướng dẫn đầy đủ: **`HUONG_DAN.md` — Bước 9**.

## Mặc định: Joern headless (không UI)

**Windows (PowerShell)** — một dòng mỗi lệnh; không dùng `\` xuống dòng (bash):

```powershell
$env:JAVA_OPTS="-Xmx14g"
python scripts/joern/run_joern_shards.py --shard-size 2000 --joern-exe "C:\joern-cli\joern.bat"
python scripts/joern/run_joern_pipeline.py --steps convert --skip-joern --require-dots
```

Hoặc pipeline đủ bước (materialize + Joern + convert):

```powershell
$env:JAVA_OPTS="-Xmx14g"
python scripts/joern/run_joern_pipeline.py --joern-exe "C:\joern-cli\joern.bat"
```

Materialize → `joern --script joern_export_dots_template.sc` → DOT → JSON.

## Một snippet (predict / demo)

```powershell
python scripts/joern/cpg_from_snippet.py --code_file path\to\sample.java --sample_id demo_001
```

## Script trong thư mục

| File | Việc |
|------|------|
| `materialize_java_for_joern.py` | CSV → `data/interim/joern_java/*.java` + manifest |
| `joern_export_dots_template.sc` | **Headless** — importCode + dotCpg14 |
| `export_method_cpg14.sc` | Fallback khi đã có CPG trong Joern shell |
| `convert_joern_dots_to_cpg_json.py` | DOT + manifest → `data/interim/cpg/<sample_id>.json` |
| `cpg_from_snippet.py` | Một file Java → một JSON |
| `run_joern_pipeline.py` | Điều phối pipeline đầy đủ |
| `run_joern_shards.py` | Joern theo shard (~2000 file) |

Sau `data/interim/cpg/*.json` → **Bước 10** (`HUONG_DAN.md`: node2vec → PyG → GCN).
