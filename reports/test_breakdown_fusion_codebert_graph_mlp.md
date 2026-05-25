# Phân tích test — Fusion (CodeBERT + graph + MLP)

Số lớp: **12**. Metric macro lấy từ `metrics.json`.

## Độ đo tổng

| Độ đo | Giá trị |
|---|---:|
| Accuracy | 0.9188 |
| F1 (macro) | 0.8603 |

## Tổng hợp tập kiểm tra

| | Số mẫu | Tỷ lệ |
|---|---:|---:|
| Tổng mẫu | 3041 | 100% |
| Dự đoán đúng | 2794 | 91.88% |
| Dự đoán sai | 247 | 8.12% |

## Theo từng lớp nhãn chuẩn

Cột **Đúng** / **Sai**: số mẫu thuộc lớp đó được phân loại đúng hoặc sai.

| Nhãn chuẩn | Số mẫu | Đúng | Sai |
|---|---:|---:|---:|
| safe | 2048 | 1859 | 189 |
| command_injection | 58 | 49 | 9 |
| cwe_129 | 208 | 208 | 0 |
| cwe_23 | 67 | 61 | 6 |
| cwe_36 | 55 | 45 | 10 |
| cwe_470 | 48 | 46 | 2 |
| external_config | 44 | 44 | 0 |
| format_string | 55 | 54 | 1 |
| http_splitting | 122 | 119 | 3 |
| sql_injection | 225 | 204 | 21 |
| xpath_injection | 49 | 44 | 5 |
| xss | 62 | 61 | 1 |
