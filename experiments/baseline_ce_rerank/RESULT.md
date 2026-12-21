# Baseline CE42 + rerank TEST5000 hoàn tất

Người dùng xác nhận output ducanh2403/2-vi-cai-kia-qua-nhieu/v281. Checkpoint nguồn BaselineCE42 ducanh3/notebook7bc83c4c76/v188 best9, ứng viên sinh ởTESTv189. Notebook mới chỉ tải gói câu/token/điểm đãlưu qua publicGitHubcommit0afccce và khóaSHA, không tải checkpoint hay yêu cầu quyền đọc notebook khác. Không train hay sinhcaptionmới.

| Cấu hình | BLEU4 | METEOR | CIDEr | SPICE | CHAIRs% | CHAIRi% | Recall% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline |37,73|28,45|119,96|21,38|5,22|3,69|42,97|
| Baseline + rerank |37,48|29,00|122,98|22,25|4,46|3,04|44,38|
| M1 + M2 |38,01|28,85|121,41|21,91|4,70|3,29|43,45|
| M1 + M2 + rerank |37,28|29,34|123,41|22,70|3,76|2,59|44,81|

Tất cả cùngCEseed42/TEST5000/beam5, rerankDCO=.3/.4/.3. Baseline RR tăng3,02CIDEr, giảmCHAIRs0,76pp. M2RR tăng2,01CIDEr, giảmCHAIRs0,94pp soM2top1. So sánh hai cấu hình cùngRR còn+0,43CIDEr/−0,70ppCHAIRs ởM2; không quy toàn bộ mức tăng từ119,96→123,41 cho kiến trúcM2. CIDEr chưa có bootstrapCI ở cặp này.

Baseline rerank sửa81câu bịcờ, phát sinh43câu mới, McNemar exact hai phía p=0,00082026. BaselineRR→M2RR có126hếtcờ/91mới, p=0,0207812. Cả hai p chưa hiệu chỉnh đa kiểm định, phân tích bổ sung trên mộtseed. Không đưa vào họHolmcũ như đã được địnhtrước.

Kiểm tra sourceSHA, historicaltop1, endpointSHA,25.000điểmDCO/10.000caption,CHAIRcounts/Recall/cùngGT/selectorparityPASS. Không chạy lại model/scorer trênhost. NLLgiữ cùngcaptioner lịch sử, không phải đánh giálikelihood của câu đãrerank.
