# Việc6 — độ bao phủ đối tượng

Hoàn tất08/12/2026. Chỉ tính số học từ11 cấu hình caption/CHAIR TEST5000 đã lưu, không chạy lại captioner, detector, tokenizer hay metric scorer; không dùng GPU.

## Định nghĩa

“Lượt nhắc/câu” là tổng số từ/cụm được CHAIR ánh xạ về lớp COCO, có tính lặp. “Lớp/câu” là số lớp COCO khác nhau được nhắc trong mỗi câu. Đây không phải số cá thể vật lý: “two people” vẫn có thể chỉ tương ứng một lớp person. “Lớp đúng/câu” là số lớp khác nhau giao với GT theo CHAIR.

Recall chính là micro: tổng số lớp đúng theo từng ảnh / tổng số lớp GT theo từng ảnh. GT theo CHAIR kết hợp annotation và caption tham chiếu; không dùng YOLO làm nhãn. TổngGT=15.746 lớp-ảnh cho5000ảnh. Có34ảnh GT rỗng: giữ chúng trong các chỉ số khác, chỉ loại khỏi mẫu số macro recall bổ sung (4966ảnh). Không đồng nhất micro recall với recall trung bình từng ảnh hoặc recall của YOLO.

## So sánh kiến trúc sau CE, seed42

| Cấu hình | Lượt nhắc/câu | Lớp/câu | Lớp đúng/câu | Recall (%) | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|---:|---:|---:|
| Baseline matched decoder3 | 1.460 | 1.406 | 1.353 | 42.970 | 5.220 | 3.685 |
| M2-only | 1.469 | 1.416 | 1.368 | 43.452 | 4.700 | 3.295 |
| Full (M2+M3) | 1.463 | 1.410 | 1.370 | 43.490 | 3.960 | 2.802 |

Baseline→Full: lượt nhắc1,4598→1,4634 (tăng0,0036/câu), lớp đúng1,3532→1,3696 và recall42,970→43,490% (+0,521điểm phần trăm), trong khi CHAIRs5,22→3,96%. M2→Full: lượt nhắc1,4690→1,4634 (giảm0,0056), lớp đúng1,3684→1,3696 và recall43,452→43,490%, CHAIRs4,70→3,96%. Về điểm quan sát, giảm CHAIR của Full không gắn với giảm rõ độ bao phủ; chưa là kiểm định mới về chênh lệch recall hoặc đối chứng matched-capacity.

## Rerank trên cùng ứng viên/checkpoint, seed43

D=decoder; O=điểm nhất quán đối tượng; C=CLIP. D+O giữ tỷ lệ0,5/0/0,5; D+C+O giữ0,3/0,4/0,3. Full CE v179 và Full SCST2 v202; dữ liệu bảy chính sách từ outputv226 đã audit. Hai nhóm seed42/43 tách riêng.

| Checkpoint / chính sách | Lượt nhắc/câu | Lớp/câu | Lớp đúng/câu | Recall (%) | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|---:|---:|---:|
| CE / D | 1.470 | 1.418 | 1.377 | 43.713 | 4.060 | 2.803 |
| CE / O | 1.427 | 1.368 | 1.346 | 42.754 | 2.140 | 1.528 |
| CE / D+O | 1.457 | 1.404 | 1.375 | 43.649 | 2.900 | 2.018 |
| CE / D+C+O | 1.518 | 1.452 | 1.415 | 44.932 | 3.660 | 2.451 |
| SCST2 / D | 1.591 | 1.544 | 1.488 | 47.263 | 5.420 | 3.558 |
| SCST2 / O | 1.509 | 1.456 | 1.430 | 45.421 | 2.520 | 1.749 |
| SCST2 / D+O | 1.574 | 1.526 | 1.487 | 47.212 | 3.780 | 2.503 |
| SCST2 / D+C+O | 1.585 | 1.533 | 1.491 | 47.333 | 4.040 | 2.688 |

## O có giảm lỗi bằng cách nhắc ít đối tượng hơn?

**Có đánh đổi độ bao phủ, nhưng dữ liệu chưa cho phép nói toàn bộ lợi ích chỉ do nhắc ít hơn.**

- CE O soD: lượt nhắc giảm2,93% (1,4696→1,4266), recall giảm0,959điểm phần trăm, lớp đúng giảm1,3766→1,3464. CHAIRs4,06→2,14%; CHAIRi2,803→1,528%.
- SCST2 O soD: lượt nhắc giảm5,13% (1,5908→1,5092), recall giảm1,842điểm phần trăm, lớp đúng giảm1,4884→1,4304. CHAIRs5,42→2,52%; CHAIRi3,558→1,749%.
- SoDCO, O mất2,178điểm recall ở CE và1,912điểm ở SCST2; lớp đúng/câu cũng giảm cả hai. Vì vậy không lấy CHAIRs thấp nhất của O làm bằng chứng nó tạo mô tả tốt nhất.
- CHAIRi cũng giảm rõ ở O: tỷ lệ lỗi trên chính tổng số lượt nhắc thấp hơn, không chỉ số câu bị cờ thấp hơn. Đây là tín hiệu lựa chọn lớp thận trọng hơn, nhưng không phân tách nhân quả hoàn toàn khỏi hiệu ứng chọn ít lớp/loại lớp dễ hơn.
- O không đơn giản chọn câu ngắn hoặc không nhắc gì: CE9,384từ/câu soD9,288; SCST8,817 soD8,781. Tỷ lệ câu không có lớp COCO cũng thấp hơnD: CE6,06 vs7,48%; SCST4,46 vs4,88%. O thay đổi nội dung được nhắc, không chỉ cắt độ dài.

D+O đáng chú ý: soD, recall chỉ giảm0,064điểm ởCE và0,051điểm ởSCST, trong khi CHAIRs giảm4,06→2,90% và5,42→3,78%. DCO soD nâng recall43,713→44,932% ởCE và47,263→47,333% ởSCST, đồng thời giảm CHAIRs. Các số này giúp trình bày sự đánh đổi giữa độ bao phủ và lỗi; không phải cơ sở đổi chính sách từTEST.

## Kiểm tra và giới hạn

88 kiểm tra PASS: SHA nguồn đã lưu, cùng5000ID/GT, liên kết caption, tái lập CHAIRs/i lịch sử cho11cấu hình, phân hoạch593/4407, các chỉ số hữu hạn và fixture phân biệt lượt nhắc/lớp/recall. Không rerun scorer; câu và nhãn CHAIR giữ nguyên.

File METRICS.csv có33dòng:11cấu hình × TEST5000/val2017(593)/train2017(4407), kèm macro recall, từ/câu và tỷ lệ câu không có đối tượng. RESULT.json có số đếm nguyên, SHA nguồn và so sánh O−D/O−DCO theo ảnh. Macro và micro khác trọng số nên không trộn trong cùng cột báo cáo.

Giới hạn: từ đa nghĩa, từ đồng nghĩa và thiếu annotation có thể gây sai nhãn CHAIR; đây là độ bao phủ lớp COCO theo bộ quy tắc đó. O vẫn dựa YOLO đã có giao4407ảnh train2017; nhóm593là detector-validation, không gọi hoàn toàn sạch. Các số là mô tả hồi cứu trênTEST, chưa thêmCI/kiểm định mới. Không kết luận cơ chế hoàn toàn độc lập detector hoặc quan hệ/thuộc tính đã được xác minh.

Khuyến nghị: báo cáo kèm recall và số lớp đúng/câu khi nói về giảm ảo giác. Full và DCO duy trì độ bao phủ tốt hơnO; giữ quyết định trọng số từ quy trình VALID, không chọn lại theo bảngTEST này. Không sửa bản thảo trong lượt tính số liệu này.
