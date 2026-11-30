# Kiểm tra cặp prompt–vùng TRAIN trước khi cải tiến M3

**Chọn Accelerator: None (CPU), bật Internet. Không cần Secret, checkpoint hoặc GPU.**

Gắn2 Dataset:
1. `ducanh2403/csa-prompt-full-karpathy-v175`
2. `vuthetam/mscoco-2014`

Cache175 chứa câu prompt và cặp box gốc đã dùng để tạo đầu vào M3. Lượt này không cần Dataset patch SCST hoặc output v202. Nếu Dataset đặt tên thư mục khác, sửa `PROMPT_ROOT`/`COCO_ROOT` ở cell cấu hình.

Notebook kiểm tra200 ảnh Karpathy TRAIN/restval, thống kê đối chiếu annotation cho mọi slot trong những ảnh này và tạo trang xem tối đa50cặp đối tượng +20cặp quan hệ. COCO annotation chỉ hỗ trợ đánh giá lớp và vị trí; không tự xác nhận câu quan hệ đúng. Thiếu GT cùng lớp/IoU thấp được ghi là chưa xác nhận, không tự gán prompt sai.

Nếu trong Input chưa có official instance annotations, notebook tải đúng archive COCO và kiểm SHA; giữ trong Output để tái sử dụng. Có thể đặt `ANNOTATION_SOURCE` là file archive hoặc thư mục instances đã gắn. Chỉ tải một số ảnh review nếu không tìm được ảnh/zip ảnh tại các đường dẫn COCO phổ biến. Không tải lại toàn bộ ảnh COCO, trích feature hoặc chạy mô hình.

Chạy xong gửi `native_prompt_region_train_audit_v1_review.zip`. ZIP có `review.html` với ảnh nhúng, ảnh JPEG tương ứng và dữ liệu cặp/annotation để kiểm tra. Giải nén rồi mở HTML để xem box và chấm; tải nhãn bằng nút **Tải nhãn JSON**. Nhãn ban đầu đều Chưa chấm. Có thể gửi ZIP trước để tôi xem ảnh và chấm, sau đó bạn kiểm tra lại.

Giữ toàn bộ Output, đặc biệt archive annotation nếu đã tải. ZIP review loại archive lớn nhưng giữ trang xem và ảnh. Nếu ảnh tải lỗi, summary ghi rõ và HTML hiển thị tình trạng; không coi lỗi tải ảnh là prompt sai. Giới hạn1h là thời điểm dừng, không phải ETA. Không tự huấn luyện sau lượt kiểm tra này.
