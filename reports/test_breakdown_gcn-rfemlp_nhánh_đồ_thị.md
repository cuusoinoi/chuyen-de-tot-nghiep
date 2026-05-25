# Phân tích test — GCN-RFEMLP (nhánh đồ thị)

Số lớp: **12**. Metric macro lấy từ `metrics.json`.

## Độ đo tổng

| Độ đo | Giá trị |
|---|---:|
| Accuracy | 0.7593 |
| F1 (macro) | 0.5437 |

## Tổng hợp tập kiểm tra

| | Số mẫu | Tỷ lệ |
|---|---:|---:|
| Tổng mẫu | 3041 | 100% |
| Dự đoán đúng | 2309 | 75.93% |
| Dự đoán sai | 732 | 24.07% |

## Theo từng lớp nhãn chuẩn

Cột **Đúng** / **Sai**: số mẫu thuộc lớp đó được phân loại đúng hoặc sai.

| Nhãn chuẩn | Số mẫu | Đúng | Sai |
|---|---:|---:|---:|
| safe | 2048 | 1641 | 407 |
| command_injection | 58 | 21 | 37 |
| cwe_129 | 208 | 196 | 12 |
| cwe_23 | 67 | 43 | 24 |
| cwe_36 | 55 | 16 | 39 |
| cwe_470 | 48 | 22 | 26 |
| external_config | 44 | 24 | 20 |
| format_string | 55 | 53 | 2 |
| http_splitting | 122 | 95 | 27 |
| sql_injection | 225 | 123 | 102 |
| xpath_injection | 49 | 23 | 26 |
| xss | 62 | 52 | 10 |
