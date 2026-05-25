# Ma trận nhầm lẫn — so sánh các nhánh

Số lớp: **12** (nguồn nhãn: `D:\Chuyen de tot nghiep\metadata\num_classes.json + label_map.json`).

## Ảnh gộp (dễ đối chiếu)

| File | Mô tả |
|---|---|
| `reports\confusion_matrices_combined_counts.png` | Số mẫu — các nhánh cạnh nhau |
| `reports\confusion_matrices_combined_normalized.png` | Chuẩn hóa theo hàng (%) — dễ so sánh lớp hiếm |

## Từng nhánh (file riêng trong `runs/`)

| Nhánh | Accuracy (test) | metrics.json | confusion_matrix.png |
|---|---:|---|---|
| CodeBERT | 92.01% | `runs\codebert\metrics.json` | `runs\codebert\confusion_matrix.png` |
| GCN → RFEMLP | 75.93% | `runs\gcn_rfemlp\metrics.json` | `runs\gcn_rfemlp\confusion_matrix.png` |
| Fusion | 91.88% | `runs\fusion\metrics.json` | `runs\fusion\confusion_matrix.png` |

## Cách đọc

- **Hàng** = nhãn thật (ground truth), **cột** = nhãn dự đoán.
- Ảnh **chuẩn hóa theo hàng**: mỗi ô = % trong lớp thật đó (recall từng lớp trên đường chéo).
- So sánh nhánh: xem lớp nào bị nhầm sang lớp nào (ô ngoài đường chéo).

## Lệnh tạo lại

```bash
python scripts/plot_confusion_matrices.py --repo-root .
```
