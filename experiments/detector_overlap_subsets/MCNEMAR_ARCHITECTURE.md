# Việc7 — McNemar CHAIRs cho ba cặp mô hình

Cùng TEST5000, CE seed42; Full+rerank là chính checkpointFull42 với DCO0,3/0,4/0,3. Không trộn với SCST hoặc seed43.

b: trước có cờ CHAIR, sau hết; c: trước không có cờ, sau có. “Sửa/phát sinh” chỉ nói theo nhãn CHAIR, không phải xác nhận người chấm.

| Cặp | CHAIRs trước → sau (%) | b | c | Δ điểm % | p exact hai phía | p Holm3 |
|---|---|---:|---:|---:|---:|---:|
| Baseline → Full | 5.22 → 3.96 | 162 | 99 | -1.26 | 0.00011578783 | 0.00034736348 |
| M2 → Full | 4.70 → 3.96 | 132 | 95 | -0.74 | 0.016685316 | 0.016685316 |
| Full → Full + rerank | 3.96 → 3.32 | 68 | 36 | -0.64 | 0.0022094329 | 0.0044188658 |

Tính p=min(1,2P[Binomial(b+c,0,5)≤min(b,c)]) bằng phân số chính xác; kiểm độc lập với recurrence nhị thức. Hiệu chỉnh Holm cho đúng ba cặp được yêu cầu trong lượt này, không ghi đè Holm3/Holm6 của các family trước. Các p ở đây vẫn là phân tích hồi cứu sau TEST.

## Diễn giải

- Baseline → Full: giảm ròng 63 caption bị cờ; có ý nghĩa ở mức0,05 sau Holm3.
- M2 → Full: giảm ròng 37 caption bị cờ; có ý nghĩa ở mức0,05 sau Holm3.
- Full → Full + rerank: giảm ròng 32 caption bị cờ; có ý nghĩa ở mức0,05 sau Holm3.

Kiểm định theo ảnh cho đầu ra cố định không chứng minh tính ổn định qua seed hoặc tách riêng tác dụng mask, embedding chữ hay số tham số. Full có thêm tham số soM2; rerank có detector;4407ảnh giao train2017 củaYOLO và593ảnh detector-validation vẫn là giới hạn. Các phân tích nhóm/CI trước giữ nguyên. Không suy p này cho CIDEr/CHAIRi hoặc mọi kiến trúc khác. Không tự sửa bản thảo.

16 checks PASS; helper exact/Holm kiểm lại bằng bộ6fixture có sẵn. Nguồn/SHA và4ô ghép trong JSON; danh sách b/c theoID trong CSV riêng. Không model/scorer/bootstrap/GPU.
