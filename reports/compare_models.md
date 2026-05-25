# So sánh mô hình — phát hiện lỗ hổng Java (multi-class)

Ba nhánh chính (luận văn): **CodeBERT** | **GCN-RFEMLP** (MLP trên đặc trưng đồ thị) | **Fusion** (ghép vector + MLP đa lớp).

Metric **test**: accuracy và **macro** P/R/F1 (phù hợp dữ liệu lệch class).
`runs/final_model/` là gói inference — số liệu test Fusion lấy từ `runs/fusion/metrics.json` (hoặc thư mục `--fusion-dir`).

| Mô hình | Test (mẫu) | Đúng | Sai | % đúng | Accuracy | F1 (macro) | Val F1 best |
|---|---:|---:|---:|---:|---:|---:|---:|
| CodeBERT (nhánh chuỗi) | 3041 | 2798 | 243 | 92.01% | 0.9201 | 0.8665 | 0.8706 |
| GCN-RFEMLP (nhánh đồ thị) | 3041 | 2309 | 732 | 75.93% | 0.7593 | 0.5437 | 0.5561 |
| Fusion (CodeBERT + graph + MLP) | 3041 | 2794 | 247 | 91.88% | 0.9188 | 0.8603 | 0.8745 |

### Metric đầy đủ (macro P/R/F1)

| Mô hình | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---:|---:|---:|
| CodeBERT (nhánh chuỗi) | 0.8288 | 0.9233 | 0.8665 |
| GCN-RFEMLP (nhánh đồ thị) | 0.5437 | 0.6366 | 0.5437 |
| Fusion (CodeBERT + graph + MLP) | 0.8065 | 0.9321 | 0.8603 |

## Nguồn file

- **CodeBERT (nhánh chuỗi)**: `runs\codebert\metrics.json`
- **GCN-RFEMLP (nhánh đồ thị)**: `runs\gcn_rfemlp\metrics.json`
  - precision_macro ≈ mean(per_class); recall_macro ≈ mean(per_class)
- **Fusion (CodeBERT + graph + MLP)**: `runs\fusion\metrics.json`

## Gợi ý đọc kết quả

- **F1 (macro) test cao nhất** trong bảng: **CodeBERT (nhánh chuỗi)** (0.8665).
- Chi tiết từng class: xem `per_class` trong từng `metrics.json`.
- Ma trận nhầm lẫn gộp: `python scripts/plot_confusion_matrices.py` → `reports/confusion_matrices_combined_*.png`.
- Từng nhánh: `runs/<nhánh>/confusion_matrix.png` và `confusion_matrix_normalized.png`.
