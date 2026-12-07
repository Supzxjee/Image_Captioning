# Việc7: McNemar CHAIRs — 08/12/2026

Người dùng yêu cầu ba cặp Baseline→Full, M2→Full, Full→Full+rerank. Chốt phạm vi CE seed42 cho cả ba để tránh trộn mô hình/seed/SCST. Dùng caption/cờ đã khóa trong PAIRED_INPUT.csv với SHA INPUT_MANIFEST.json; không scorer/model/GPU. Rerank là DCO0.3/0.4/0.3 của chính checkpointFull42 đã audit.

b=trước bị CHAIR gắn cờ, sau hết; c=trước không có cờ, sau có. Exact hai phía theo Binomial(b+c,.5), không mid-p/chi-square. Báo4ô ghép, b/c, số câu bị cờ, CHAIRs và chênh lệch; Holm cho đúng family3 cặp người dùng yêu cầu trong lượt này, alpha.05. Đây là family riêng, không ghi đè family3/family6 đã báo trước. M2→Full đã tính trước: reuse đối chiếu b132/c95 và pexact, không chạy lại score/bootstrap. Kiểm bằng recurrence độc lập và fixture helper có sẵn.

Giới hạn: TEST hồi cứu, một seed, CHAIRlexicon/COCOgroundtruth có thể nhiễu, YOLOtrain-overlap4407 và detectorval593 giữ nguyên; ý nghĩa thống kê theo ảnh không chứng minh mask/text/capacity riêng hoặc ổn định qua seed. Không mới train/TEST hoặc tự sửa manuscript. Ghi reportJSON/CSV, Sheet và repo.
