# Phân tích test — CodeBERT (nhánh chuỗi)

Số lớp: **12**. Metric macro lấy từ `metrics.json`.

## Độ đo tổng

| Độ đo | Giá trị |
|---|---:|
| Accuracy | 0.9201 |
| F1 (macro) | 0.8665 |

## Tổng hợp tập kiểm tra

| | Số mẫu | Tỷ lệ |
|---|---:|---:|
| Tổng mẫu | 3041 | 100% |
| Dự đoán đúng | 2798 | 92.01% |
| Dự đoán sai | 243 | 7.99% |

## Theo từng lớp nhãn chuẩn

Cột **Đúng** / **Sai**: số mẫu thuộc lớp đó được phân loại đúng hoặc sai.

| Nhãn chuẩn | Số mẫu | Đúng | Sai |
|---|---:|---:|---:|
| safe | 2048 | 1860 | 188 |
| command_injection | 58 | 47 | 11 |
| cwe_129 | 208 | 208 | 0 |
| cwe_23 | 67 | 55 | 12 |
| cwe_36 | 55 | 46 | 9 |
| cwe_470 | 48 | 48 | 0 |
| external_config | 44 | 43 | 1 |
| format_string | 55 | 54 | 1 |
| http_splitting | 122 | 121 | 1 |
| sql_injection | 225 | 216 | 9 |
| xpath_injection | 49 | 42 | 7 |
| xss | 62 | 58 | 4 |
