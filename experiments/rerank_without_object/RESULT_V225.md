# Rerank D+C trên CE và SCST — kết quả v225

**Phép thử hoàn tất; giả thuyết giảm ảo giác ở cả hai checkpoint không được ủng hộ đồng nhất.** CE D+C tăng CIDEr nhưng tăng CHAIR; SCST D+C giảm CHAIR với CIDEr gần như không đổi. Không thay công thức hoặc thử trọng số khác sau khi thấy TEST.

Output mới: `ducanh3/notebook7bc83c4c76/v225` (người dùng xác nhận 225, owner/slug tiếp nối câu hỏi). CE checkpoint v179 best epoch8, seed43, SHA `a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5`; ứng viên và CLIP scores giữ nguyên v183. SCST epoch2 cùng lineage nguồn v202, đánh giá D/DC v223 **tái sử dụng**, không chạy lại trong v225. Mỗi checkpoint dùng riêng 25.000 ứng viên của nó trên cùng 5.000 ảnh TEST.

## Kết quả định lượng

Điểm chất lượng caption nhân 100; CHAIR là %. D: decoder top1. DC: decoder + CLIP, tỷ lệ 3:4 cố định, O=0.

| Thang đo | CE D | CE DC | SCST D | SCST DC |
|---|---:|---:|---:|---:|
| BLEU-1 | 77,7612 | 77,8924 | 81,4365 | 81,9570 |
| BLEU-4 | 37,7903 | 37,4605 | 40,3559 | 39,8654 |
| METEOR | 28,8134 | 29,3879 | 29,1183 | 29,2956 |
| ROUGE-L | 57,9128 | 58,2568 | 59,3491 | 59,3933 |
| CIDEr | 121,9843 | 124,4583 | 132,5474 | 132,5074 |
| SPICE | 21,8257 | 22,5807 | 23,0615 | 23,4884 |
| CHAIRs | 4,06 | 4,58 | 5,42 | 4,94 |
| CHAIRi | 2,8035 | 3,0545 | 3,5580 | 3,2347 |

Tám metric CE DC được chấm mới trên Kaggle CPU. CE D replay BLEU1/4, CIDEr, ROUGE và CHAIR; METEOR/SPICE của CE D mang từ kết quả lịch sử sau xác minh caption/source/evaluator. Toàn bộ số SCST trong bảng mang nguyên từ v223 đã audit. Không gọi số reuse là mới chấm.

## Đọc kết quả theo giả thuyết đã đặt

**Sau CE, CLIP cải thiện độ phù hợp với caption tham chiếu nhưng không giảm ảo giác theo CHAIR.** CIDEr tăng 2,4740 điểm; CHAIRs tăng 0,52 điểm phần trăm, số caption có cờ tăng 203→229. Theo cặp ảnh, DC sửa 51 caption và phát sinh 77 caption có cờ, tăng ròng 26. CHAIRi cũng tăng 0,2511 điểm phần trăm, nên chiều xấu không chỉ ở CHAIRs.

DC thay caption ở 2.918/5.000 ảnh. Độ dài trung bình 9,2884→9,6754 từ, recall 43,7127→44,9130%; số đối tượng đúng được nhắc tăng đồng thời với số lượt nhắc ảo giác (206→233). Do đó không thể coi việc tăng CIDEr/SPICE hoặc mô tả nhiều đối tượng hơn là bằng chứng tự động về giảm hallucination. Việc caption dài hơn là quan sát; chưa chứng minh đó là nguyên nhân gây tăng cờ.

**Sau SCST, có lợi ích giảm ảo giác khi không dùng O trong rerank.** CHAIRs giảm 0,48 điểm phần trăm (271→247 caption có cờ), CHAIRi giảm 0,3233 điểm phần trăm. Sửa 75 và phát sinh 51, giảm ròng 24. CIDEr giảm 0,0400 điểm, không gọi là tăng chất lượng trên mọi thang đo. Đây là bằng chứng điểm O không phải điều kiện bắt buộc để rerank giảm CHAIR tại checkpoint SCST này, nhưng kết quả CE cho thấy lợi ích đó không ổn định giữa hai giai đoạn.

**Không có bằng chứng từ phép thử này để bỏ O hoặc thay thế công thức chính bằng D+C.** Để tham chiếu, trên cùng CE v179/candidate v183, DCO đã ghi nhận CIDEr124,3639/CHAIRs3,66%; DC hiện đạt124,4583/4,58%. Ở SCST v202, DCO132,8530/4,04% so với DC132,5074/4,94%. Các mốc DCO là kết quả đã có, không chấm mới hoặc chọn công thức theo TEST trong v225. Chúng cho thấy vai trò bổ sung của O trong các tập ứng viên này; O vẫn là heuristic dựa trên detector, không là nhãn đúng/sai khách quan.

## Kết luận nên dùng

> Xếp hạng bằng điểm decoder và CLIP làm giảm CHAIRs ở checkpoint sau SCST nhưng tăng CHAIRs ở checkpoint sau CE. Vì vậy, lợi ích giảm ảo giác của rerank không hoàn toàn đòi hỏi điểm nhất quán đối tượng, song cũng không xuất hiện đồng nhất khi chỉ sử dụng hai tín hiệu decoder và CLIP. Điểm đối tượng tiếp tục cung cấp tín hiệu bổ sung trong cấu hình đầy đủ.

Chỉ quy tắc chọn câu D/DC không nhận dữ liệu detector. Các caption ứng viên Full vẫn đi qua M3 sử dụng vùng detector; phép thử không loại bỏ ảnh hưởng tiền huấn luyện YOLO/giao ảnh TEST hoặc chứng minh toàn hệ thống độc lập detector. CHAIR không đo độ đúng của thuộc tính, hành động hay quan hệ. Một lineage seed43, TEST đã quan sát lịch sử, chưa kiểm định ý nghĩa thống kê hoặc độ ổn định nhiều seed.

## Audit và bàn giao

- ZIP SHA256 `330d105d11db36e2a6aefc2989b02b85be5a06ddc06bcaea9e80dbb9bea7194e`; 40 text members đọc/cache một lần. Không load checkpoint, pickle hoặc JAR.
- **150 kiểm tra PASS:** năm source SHA; snapshot nén/giải nén/URL; cohort/reference; 25.000 beam; exact D và DC rank/caption replay; evaluator metadata/CHAIR source/smoke; đủ tám metric; trung bình CIDEr từng ảnh; CHAIR counts/transitions; độ dài/recall; hai bảng CSV; SCST reuse khớp nguyên v223.
- Host chỉ thực hiện hash/metadata, phép chọn câu stdlib và tổng hợp các số đếm đã có trong CHAIR output. Không chạy lại official scorer, Java, mô hình, CLIP, YOLO hoặc notebook Kaggle.
- `RESULT_V225.json` và `audit_result.py` chứa bằng chứng chi tiết. `run1_review_cache/comparison_ce_scst_x100.csv` là bảng bốn cấu hình; không có điểm DCO được tính mới trong lượt này.

Quyết định: hoàn tất phép thử đã yêu cầu, giữ kết quả trái giả thuyết trong báo cáo, giữ công thức DCO hiện tại. Chưa sửa bài báo/Word/LaTeX, chưa tuning hoặc chuẩn bị train mới.
