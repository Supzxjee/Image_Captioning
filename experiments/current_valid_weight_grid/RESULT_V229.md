# Kết quả quét trọng số VALID CE179 / SCST202 — v229

Nguồn CPU: `ducanh3/notebook7bc83c4c76`, version 229 do người dùng xác nhận; owner/slug theo mạch phiên, chưa xác minh API. Checkpoint giữ CE v179 và SCST epoch2 v202, seed43. Không huấn luyện, sinh lại caption, chạy mô hình hoặc scorer trên máy local.

## Kết luận

Giữ D/C/O = **0,3/0,4/0,3**. Đây là bộ duy nhất trong 66 bộ đạt đồng thời các ràng buộc trên TUNE2000 ở cả hai checkpoint: CIDEr và recall không giảm, CHAIRs/i không tăng so với bộ gốc. Do bộ được chọn chính là bộ gốc, CHECK không có cải thiện nghiêm ngặt; `accepted=false` là giữ cấu hình, không phải lỗi lượt chạy.

Đây là xác minh hồi cứu trên VALID sau khi các kết quả TEST đã được xem. Không được viết rằng lượt này là bằng chứng ban đầu đã chọn trọng số trước TEST. Kết quả bảo vệ một lựa chọn cân bằng theo tiêu chí đã khóa, không chứng minh tối ưu toàn cục hoặc mọi tín hiệu luôn hữu ích.

## CHECK3000: bộ gốc và D+O

CIDEr/BLEU-4 nhân100; CHAIRs, CHAIRi và recall theo %. D+O dùng trọng số 0,5/0/0,5.

| Checkpoint | D/C/O | CIDEr | BLEU-4 | CHAIRs | CHAIRi | Recall |
|---|---|---:|---:|---:|---:|---:|
| CE | 0,3/0,4/0,3 | 126.726 | 38.477 | 3.567 | 2.530 | 44.187 |
| CE | 0,5/0/0,5 | 124.307 | 38.292 | 2.933 | 2.163 | 42.842 |
| SCST epoch2 | 0,3/0,4/0,3 | 136.444 | 41.411 | 4.100 | 2.687 | 46.833 |
| SCST epoch2 | 0,5/0/0,5 | 135.560 | 41.366 | 3.933 | 2.611 | 46.455 |

So với D+O, bộ gốc tăng CIDEr **2,419 điểm ở CE** và **0,884 điểm ở SCST**, nhưng CHAIRs cao hơn tương ứng **0,633 và 0,167 điểm phần trăm**. D+O có ít câu bị CHAIR gắn cờ hơn: CE 88 so với107; SCST118 so với123. Vì vậy không thể tuyên bố DCO tốt hơn DO về mọi thước đo.

Trên TUNE, D+O bị loại do giảm CIDEr và recall ở CE, giảm recall ở SCST. Trên CHECK, D+O giảm cả CIDEr và recall ở cả hai checkpoint. Recall ở đây là độ bao phủ lớp đối tượng theo bộ quy tắc CHAIR, không phải recall của detector. D+O đồng thời giảm CHAIRs/i; đây là đánh đổi chất lượng/độ bao phủ với số lỗi đối tượng, không phải bằng chứng DO vô ích.

## Bộ có CIDEr cao nhất nếu bỏ ràng buộc

TUNE max-CIDEr trung bình chọn D/C/O=**0,4/0,4/0,2**. CIDEr CE124,652 và SCST133,808, so với bộ gốc124,277 và133,496. Tuy nhiên CHAIRs tăng CE3,35→3,50% và SCST4,60→4,95%; CHAIRi cũng tăng, recall giảm cả hai. Bộ này bị loại theo quy tắc đã khóa; không chuyển sang chọn nó hoặc bộ khác sau khi xem CHECK.

## Cách dùng trong bài báo

Có thể viết: “Khảo sát 66 tổ hợp trọng số trên VALID, với các ràng buộc đồng thời về chất lượng chú thích, độ bao phủ và lỗi đối tượng, giữ lại cấu hình (0,3;0,4;0,3). Tổ hợp chỉ dùng decoder và điểm đối tượng làm giảm CHAIR nhưng đánh đổi CIDEr và độ bao phủ.” Phần thiết lập phải ghi đúng đây là phân tích hồi cứu, không mô tả thành quy trình chọn ban đầu trước TEST.

Không gọi bộ gốc là đạt CIDEr cao nhất trong toàn bộ lưới; nó chỉ tốt nhất trong tập thỏa ràng buộc (tập này chỉ có chính nó). Những khác biệt ở CHECK là điểm quan sát; lượt này chưa tính CI hay kiểm định cho chênh lệch.

## Kiểm tra và tài liệu đi kèm

308 kiểm tra metadata/SHA/mã nguồn/split/coverage/caption và tính lại số học từ điểm đã lưu PASS. Tính lại 132 dòng TUNE, quyết định chọn/giữ và CIDEr/CHAIR/recall của các dòng CHECK. BLEU-4 đối chiếu với bảng đã lưu, không chạy lại scorer. Phiên bản evaluator khớp sáu SHA đã khóa; script ghi selection lock trước khi chấm CHECK. Không có bằng chứng thời gian độc lập ngoài luồng mã để tái dựng thứ tự thực thi.

- `CPU_RESULT_V229.json`: nguồn, ZIP SHA, checks và kết quả đầy đủ.
- `WEIGHT_GRID_V229.csv`: 132 dòng TUNE (66 bộ ×2 checkpoint).
- `CHECK_V229.csv`: 6 dòng CHECK (bộ gốc/được chọn/DO ×2 checkpoint); bộ gốc và được chọn trùng nhau.
- `PROTOCOL.md`: tiêu chí đã khóa, giữ nguyên.

Khuyến nghị: hoàn tất phần phân tích trọng số tại đây, giữ cấu hình gốc; không cần thêm lượt train hay TEST để xử lý câu hỏi này. Không tự sửa bản thảo trong lượt kiểm tra ZIP này.
