# Ablation rerank — COMPLETE, 04/12/2026

Output: `ducanh3/notebook7bc83c4c76/v223` (user xác nhận223, owner/slug tiếp nối ngữ cảnh). Nguồn mô hình và ứng viên vẫn là v202, Full B16 seed43 sau SCST epoch2, checkpoint SHA `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`. Đây là ba cách **chọn câu trên cùng25.000ứng viên/5.000ảnh**, không phải ba mô hình huấn luyện lại.

## Kết quả TEST5000

Điểm chất lượng caption nhân100; CHAIR tính %. Bôi đậm giá trị tốt nhất trong ba cách chọn câu.

| Thang đo | D: decoder | DC: decoder + CLIP | DCO: decoder + CLIP + đối tượng |
|---|---:|---:|---:|
| BLEU-1 | 81,44 | 81,96 | **82,06** |
| BLEU-4 | **40,36** | 39,87 | 40,04 |
| METEOR | 29,12 | 29,30 | **29,34** |
| ROUGE-L | 59,35 | 59,39 | **59,48** |
| CIDEr | 132,5474 | 132,5074 | **132,8530** |
| SPICE | 23,06 | 23,49 | **23,55** |
| CHAIRs | 5,42 | 4,94 | **4,04** |
| CHAIRi | 3,5580 | 3,2347 | **2,6880** |

Nhánh DC được chấm mới đủ8thang đo. D/DCO replay BLEU1/4,CIDEr,ROUGE và CHAIR; METEOR/SPICE của hai mốc được reuse từ nguồn202 đã audit sau kiểm caption/source/evaluator. Không ghi các giá trị reuse là mới tính lại.

## Ý nghĩa của từng điểm rerank

**CLIP bổ sung tín hiệu phù hợp ảnh–câu nhưng không làm tăng mọi thang đo.** D→DC: CIDEr−0,0400; BLEU4−0,4905; SPICE+0,4269; CHAIRs giảm0,48điểm phần trăm. Theo CHAIR,75caption chuyển từ có sang không có ảo giác và51caption chuyển ngược lại, giảm ròng24caption (271→247).

**O có lợi ích bổ sung ngoài CLIP trên đúng tập ứng viên này.** Giữ tỷ lệ D:C=3:4, thêm O đưa CIDEr132,5074→132,8530 (+0,3456), CHAIRs4,94→4,04% (−0,90điểm phần trăm; giảm tương đối18,22%), CHAIRi3,2347→2,6880%. Có172/5000caption được đổi lựa chọn; theo CHAIR47caption chuyển có→không ảo giác,2caption chuyển không→có, giảm ròng45 (247→202). Đây là so sánh phù hợp để làm rõ tác dụng của điểm nhất quán đối tượng.

**Toàn bộ rerank so với decoder top1:** CIDEr+0,3056 và CHAIRs−1,38điểm phần trăm (giảm tương đối25,46%), số caption có ảo giác271→202. BLEU4 vẫn thấp hơn decoder0,3146; không tuyên bố tất cả chỉ số đều tăng. So DCO với DC, cả8chỉ số trong bảng tốt hơn theo hướng mong muốn ở lượt này.

Độ dài trung bình DC8,9934→DCO8,9880từ gần như không đổi; recalled unique objects7459→7453, trên15746đối tượng tham chiếu. Không diễn giải là tăng coverage/recall. CHAIR và các đối tượng detector không xác minh đúng/sai thuộc tính, hành động hay quan hệ.

## Kiểm tra và giới hạn

- ZIP50textfiles được đọc/cache một lần; sourceSHA cả8file, snapshotSHA, sourceURL, captions/references/PTB/phase seals khớp. Audit tại `audit_result.py` và `RESULT_V223.json`.
- Đủ5000IDs×5beam; D/DCO caption/rank khớp mốc lịch sử, lựa chọn DC replay đúng với tỷ lệ đã khóa. Không references trong selector.
- Evaluator source/JAR SHA metadata khớp nguồn202; user-run smoke PASS, đủ phase. Trung bình CIDEr từ5000per-image scores, CHAIR từ15000caption records và các số đếm được tổng hợp độc lập, khớp8metrics/CSV.
- Local chỉ hash/metadata/các phép đếm và chọn câu stdlib; không chạy mô hình, Torch, official scorers hoặc Java. Không load binary/JAR/pickle.
- Một checkpoint seed43; đây là phân tích bổ sung trên TEST đã quan sát lịch sử, không test mới. Không tuning weight/threshold. Chưa kiểm định ý nghĩa thống kê; chênh CIDEr nhỏ không được gọi là tăng có ý nghĩa.
- O là heuristic theo detector và CHAIR đo nhóm đối tượng. Kết quả này làm rõ đóng góp của **rerank**, không thay thế ablation kiến trúc M3/mặt nạ hay chứng minh căn chỉnh quan hệ.

Khuyến nghị: giữ công thức DCO đã khóa, dùng bảng này làm ablation các thành phần rerank trong bài hiện tại. Không cần thay kiến trúc hoặc tối ưu trọng số theo TEST từ kết quả này. Chưa sửa manuscript/Word/LaTeX hoặc khởi động thực nghiệm mới.
