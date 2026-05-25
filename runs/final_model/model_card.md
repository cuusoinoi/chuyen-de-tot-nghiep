# Vulnerability type classifier (static, multi-class)

## Kiến trúc
- Nhánh chuỗi: CodeBERT fine-tuned → [CLS] 768-dim
- Nhánh graph: CPG → GCN → RFE+MLP → 128-dim
- Fusion: nối vector cổ điển (mặc định 896-d) → **Z-score** → **MLP** (896→512→256→12 lớp)

## Kết quả test (Fusion, từ metrics.json)
- Accuracy:   0.9188
- F1 (macro): 0.8603

## Giới hạn
- Chỉ phản ánh phân bố SARD + Juliet trong tập train; class hiếm có thể yếu.

## Tham chiếu
Hussain et al. (2024) Scientific Reports — hybrid sequence + graph.
