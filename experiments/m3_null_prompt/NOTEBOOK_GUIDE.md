# Pilot M3: cho phép bỏ qua prompt

Mục đích: kiểm tra việc thêm lựa chọn không đọc prompt có giúp mô hình giảm lỗi đối tượng hay không. Đây là pilot, chưa phải mô hình đã cải thiện.

**Settings:** GPU T4 x2, Internet on. Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc nguồn `ducanh3/notebook7bc83c4c76/version202`. Không dán token vào code/chat.

**Add Input:**
1. `ducanh3/csa-scst-full-karpathy-cache-v1`
2. `vuthetam/mscoco-2014`

Checkpoint được API tải đúng v202 và kiểm tra toàn bộ SHA256. Không cần gắn output khác. Nếu gắn file thủ công, đặt đường dẫn file/root tại `CHECKPOINT_ROOT` ở cell cấu hình; vẫn chỉ nhận đúng SHA v202.

Mỗi GPU chạy một nhánh độc lập từ cùng model: GPU0 giữ M3 gốc; GPU1 thêm lựa chọn bỏ qua prompt. Đây không phải DDP. Mỗi nhánh học500 update, batch32 bằng8x4 accumulation, cùng16000 ảnh và caption TRAIN đã cache. Chỉ cập nhật M3 bằng CE; phần còn lại đóng băng ở eval mode. Đây không phải học tiếp SCST hay train lại10epoch.

Chấm cùng VALID1000 trước và sau học, beam5/top1, không TEST hoặc rerank. CIDEr dùng IDF của cùng subset1000 nên không so trực tiếp số tuyệt đối với TEST5000. Báo thêm CHAIR, recall, độ dài câu, NLL và mức bỏ qua prompt. Không chạy SPICE/METEOR trong pilot ngắn này. Có bootstrap ghép cặp và ví dụ để xem lại sau khi bạn gửi ZIP; không tự mở train dài.

Giới hạn mặc định2,5h là thời điểm dừng toàn notebook, không phải thời gian dự đoán hay số giờ GPU bị trừ. Notebook không copy toàn bộ patch cache và không trích đặc trưng mới; vẫn xác minh metadata và checksum cache đã gắn. Nếu thiếu quyền API/runtime/scorer hoặc guard lỗi, dừng và giữ output.

Gửi `m3_null_prompt_pilot500_run1_review.zip` sau lượt chạy. Giữ TOÀN BỘ output, nhất là checkpoint của hai nhánh. ZIP review không chứa trọng số lớn. Không chạy lại tự động nếu lỗi ở chấm điểm; gửi review trước để chuẩn bị recovery CPU từ caption đã lưu.
