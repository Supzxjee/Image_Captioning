# Rerank chỉ dùng decoder và CLIP — 07/12/2026

Người dùng yêu cầu kiểm tra D+C, bỏ điểm đối tượng O, trên checkpoint CE và SCST. Không thêm huấn luyện, không sinh lại ứng viên hoặc chạy CLIP/YOLO. Người dùng tự chạy notebook Kaggle CPU; host chỉ chuẩn bị mã và kiểm tra metadata/stdlib/mock, không chạy mô hình hoặc metric scorer.

## Nguồn và giả thuyết

Chọn cùng lineage Full B16 seed43: CE best epoch8 từ `ducanh3/notebook7bc83c4c76/179`, SHA `a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5`, ứng viên/CLIP đã lưu ở rerank output v183 (caption test v181). SCST epoch2 nguồn v202, SHA `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`; D/DC/DCO đã có kết quả đủ8metric v223 nên tái sử dụng sau kiểm nguồn, không chấm lại chỉ để tạo kết quả mới.

Phép thử CE so D với DC trên cùng 5000TEST×5beam, giữ nguyên normalization min–max từng ảnh, vector constant→all1, tie theo beam sớm, tỷ lệ D:C=3:4 (3/7 và4/7). Không chuyển O sang D; không điều chỉnh trọng số theo TEST. Chọn câu chỉ nhận caption/logprob/CLIPscore; không nhận detection/ROI/GT/reference. Mẫu và nguồn scorer dùng đúng lịch sử. References chỉ đưa cho evaluator sau khi đóng băng caption được chọn.

Giả thuyết: DC giảm CHAIR so với D trong từng checkpoint. Báo cáo cả kết quả tăng/giảm, độ dài và số đối tượng đúng để tránh diễn giải câu ngắn/chung chung là lợi ích toàn diện. Không lấy kết quả SCST đã thấy làm lý do đổi công thức CE. TEST đã từng được quan sát: đây là phân tích hồi cứu, không tập kiểm tra mới.

## Giới hạn diễn giải

DC không dùng YOLO trong *quy tắc rerank*, nhưng ứng viên của Full vẫn được sinh qua M3 dùng detector/ROI. Vì vậy nếu DC giảm ảo giác, chỉ chứng minh điểm O không phải nguồn duy nhất của lợi ích lựa chọn câu; không chứng minh toàn hệ thống độc lập detector hoặc loại bỏ ảnh hưởng giao ảnh tiền huấn luyện YOLO. CHAIR chỉ đo nhóm đối tượng COCO, không xác nhận quan hệ/thuộc tính.

## Phân phối và kiểm tra

Tái dùng scorer/environment đã kiểm từ v223. Snapshot CE dựa trên text đã lưu, không download checkpoint qua API hoặc cần GPU. Notebook tự tải snapshot tại commit Git cố định, kiểm SHA nén/giải nén; toàn file và kernel source <1MB. Không cần Dataset/Secret hoặc input detector.

Host kiểm 5000IDs/25000beam/CLIP/receipts/ref hashes, exact D caption và metric lịch sử; unit test selector không nhận O và không nhận reference, nonfinite/duplicates/missing rejected; AST/source closure/size/Download SHA. Người dùng chạy CPU để tính đủ8metric cho CE DC; D basic+CHAIR replay, D METEOR/SPICE reuse sau exact-caption/evaluator verification. Giữ nguồn SCST v223 dưới dạng reused. Output status không COMPLETE nếu thiếu phase; finally lưu reviewZIP/logs, không retry tự động. Chưa thay bài báo hay tuyên bố kết quả CE DC trước user-run.

## Kết quả 07/12 — v225 COMPLETE

Người dùng gửi ZIP và xác nhận output225, cùng notebook ducanh3/notebook7bc83c4c76. [Kết quả](RESULT_V225.md), [audit](RESULT_V225.json). CE D→DC: CIDEr121,9843→124,4583 nhưng CHAIRs4,06→4,58%, sửa51/phát sinh77; SCST reusev223 CHAIRs5,42→4,94%. Giả thuyết giảm CHAIR ở cả hai checkpoint không được ủng hộ đồng nhất. 150 metadata/SHA/selection/count checks PASS; không chạy model/scorer/Java local. Không đổi công thức/weights hoặc chọn lại checkpoint từ TEST; giữ DCO hiện tại và ghi rõ giới hạn M3 vẫn dùng detector upstream.
