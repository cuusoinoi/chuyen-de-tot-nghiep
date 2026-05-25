# Demo local — Gradio

Giao diện web chạy trên máy: dán/upload mã Java → nhãn lỗ hổng + biểu đồ xác suất.

## Yêu cầu

1. Đã train và export model: `runs/final_model/` (xem `HUONG_DAN.md` Bước 13).
2. Python venv với torch, transformers, torch-geometric (như train graph).
3. Tab **Fusion + Joern:** cài [joern-cli](https://github.com/joernio/joern/releases), thêm `joern` vào PATH.

## Cài đặt

```powershell
cd "D:\Chuyen de tot nghiep"
.\.venv\Scripts\activate
pip install -r requirements-graph.txt
pip install -r requirements-demo.txt
```

## Chạy

```powershell
$env:JAVA_OPTS="-Xmx4g"
python demo/app.py --model-dir runs/final_model --port 7860
```

Mở trình duyệt: http://127.0.0.1:7860

### Tham số

| Tham số | Mặc định |
|---------|----------|
| `--model-dir` | `runs/final_model` |
| `--port` | `7860` |
| `--host` | `127.0.0.1` |
| `--joern-exe` | `joern` |
| `--share` | Tạo link public Gradio (không dùng khi báo cáo) |

## Giao diện

Một ô mã Java (dán hoặc upload `.java`) → nút **Phân tích 3 nhánh**:

| Nhánh | Cần CPG? |
|-------|----------|
| **CodeBERT** | Không |
| **Graph (GCN-RFEMLP)** | Có (Joern hoặc upload JSON) |
| **Fusion** | Cùng CPG với Graph |

Bảng so sánh nhanh + 3 tab chi tiết (xác suất từng lớp).

Mẫu có sẵn: `demo/samples/sqli.java`, `xss.java`, `safe.java`.

CPG cache (Fusion + Joern): `data/interim/cpg/demo_<hash>.json` — cùng đoạn mã không chạy Joern lại.

## Troubleshooting

- **Thiếu config.json:** chạy `src/fusion/export_final_model.py` rồi trỏ đúng `--model-dir`.
- **Joern lỗi `importCpg(C:\Users\...)` / Unknown argument:** đã sửa pipeline (Windows dùng `JOERN_JAVA_DIR` / `JOERN_OUT`). Restart demo, thử lại. Hoặc **upload CPG JSON** có sẵn (tắt Joern): copy từ `data/interim/cpg/<sample_id>.json` trên máy local.
- **Joern chung:** `joern --version`, `$env:JAVA_OPTS="-Xmx4g"`, `--joern-exe "C:\joern-cli\joern.bat"`.
- **CUDA:** tự dùng GPU nếu có; CPU vẫn chạy được (chậm hơn).
