# Khảo sát độ dài token (CodeBERT)

- **Nguồn nhãn:** `metadata\labels_pipeline.csv`
- **Split:** `train`
- **Tokenization:** `glmf` (khớp `train_codebert.py`)
- **Tokenizer:** `microsoft/codebert-base` (giới hạn vị trí ≈ **512**)
- **Mẫu tokenize được:** 14625 / 14625 (thiếu mã: 0)

## Thống kê độ dài token (có special tokens)

| Chỉ số | Giá trị |
|--------|--------:|
| Min | 19 |
| Median | 398 |
| Mean | 664.9 |
| P90 | 1067 |
| P95 | 1436 |
| Max | 53979 |
| Median độ dài ký tự (mã gốc) | 1619 |

## Tỷ lệ mẫu có độ dài ≤ L (không bị truncate nếu đặt max_length = L)

| max_length (L) | % mẫu vừa khung |
|----------------:|----------------:|
| 128 | 21.9% |
| 256 | 35.7% |
| 384 | 48.0% |
| 512 | 67.3% |

## Gợi ý L theo tiêu chí “phần lớn mẫu không bị cắt”

| Mục tiêu % mẫu ≤ L | L nhỏ nhất trong các ngưỡng thử |
|---------------------:|----------------------------------:|
| 50% | **512** |
| 60% | **512** |
| 70% | **512** |

## So với pipeline hiện tại

- **`max_length` fallback script (nếu bỏ flag):** **256** → 35.7% mẫu split `train` **không** bị cắt.
- **768** là chiều **vector đặc trưng** (hidden size), **không** dùng làm max_length token.

### Khuyến nghị

- Cân nhắc **`--max_length 512`** (trần model): ~67.3% mẫu vừa khung.
- Gợi ý từ khảo sát (≈60%): **`--max_length 512`**.

- **File chốt L (dùng cho Bước 11):** `metadata/codebert_max_length.json` (trường `max_length_chosen` = 512; sửa file nếu không đồng ý gợi ý).

Chi tiết số: `D:\Chuyen de tot nghiep\reports\token_length_survey.csv`