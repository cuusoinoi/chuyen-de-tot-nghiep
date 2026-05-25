# Thống kê dữ liệu — Multi-class Vulnerability Detection

*(HUONG_DAN: huấn luyện multi-class dùng **CrossEntropyLoss** + `class_weights`; Fusion: **Fusion QCNN** (PennyLane) theo Hussain et al., *Sci Rep* 2024.)*

**Tổng mẫu**: 20701  
**Số class**: 12 (1 safe + 11 vulnerability types)  
**Imbalance ratio**: 47.6:1 (class lớn nhất / class nhỏ nhất)

## Phân bố theo class

| ID | vuln_class | Tổng | Juliet | SARD |
|---|---|---|---|---|
| 0 | safe | 14,075 | 2,837 | 11,238 |
| 1 | command_injection | 383 | 179 | 204 |
| 2 | cwe_129 | 1,388 | 972 | 416 |
| 3 | cwe_23 | 447 | 153 | 294 |
| 4 | cwe_36 | 365 | 152 | 213 |
| 5 | cwe_470 | 323 | 179 | 144 |
| 6 | external_config | 296 | 164 | 132 |
| 7 | format_string | 363 | 214 | 149 |
| 8 | http_splitting | 813 | 557 | 256 |
| 9 | sql_injection | 1,508 | 786 | 722 |
| 10 | xpath_injection | 327 | 185 | 142 |
| 11 | xss | 413 | 234 | 179 |

## Phân bố theo split

| vuln_class | Train | Val | Test |
|---|---|---|---|
| safe | 9,990 | 2,037 | 2,048 |
| command_injection | 268 | 57 | 58 |
| cwe_129 | 972 | 208 | 208 |
| cwe_23 | 313 | 67 | 67 |
| cwe_36 | 255 | 55 | 55 |
| cwe_470 | 226 | 49 | 48 |
| external_config | 207 | 45 | 44 |
| format_string | 254 | 54 | 55 |
| http_splitting | 569 | 122 | 122 |
| sql_injection | 1,053 | 230 | 225 |
| xpath_injection | 229 | 49 | 49 |
| xss | 289 | 62 | 62 |

## Class weights (cho CrossEntropyLoss)

| ID | vuln_class | Train count | Weight |
|---|---|---|---|
| 0 | safe | 9,990 | 0.1220 |
| 1 | command_injection | 268 | 4.5476 |
| 2 | cwe_129 | 972 | 1.2539 |
| 3 | cwe_23 | 313 | 3.8938 |
| 4 | cwe_36 | 255 | 4.7794 |
| 5 | cwe_470 | 226 | 5.3927 |
| 6 | external_config | 207 | 5.8877 |
| 7 | format_string | 254 | 4.7982 |
| 8 | http_splitting | 569 | 2.1419 |
| 9 | sql_injection | 1,053 | 1.1574 |
| 10 | xpath_injection | 229 | 5.3221 |
| 11 | xss | 289 | 4.2171 |

## Cân bằng lớp (chiến lược mặc định)

- **Train gốc (CSV):** 14,625 samples — **không** lặp dòng (tránh nhân ~8× công Joern).
- **Class weights:** `metadata/class_weights.json` — dùng trong `CrossEntropyLoss` (CodeBERT, GCN, RFEMLP, Fusion).
- **SMOTE fusion:** bước 11.1 — `build_fusion_dataset.py --smote` trên vector train 896-d (sau khi ghép CodeBERT + graph).

## Ghi chú

- `metadata/labels_pipeline.csv`: train + val + test (thứ tự cố định) — dùng cho JSONL, PyG, features, fusion.
- Không kết hợp SMOTE fusion + oversample CSV; ablation: chỉ weights / chỉ SMOTE / legacy oversample.