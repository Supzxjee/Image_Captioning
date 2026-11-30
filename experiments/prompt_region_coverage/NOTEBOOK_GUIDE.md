# Kiểm tra prompt có thiếu đối tượng hữu ích không

**CPU — Accelerator None, Internet On. Không cần Secret hay checkpoint.**

Gắn đúng 4 Dataset (đường dẫn đã điền ở cell cấu hình):

1. `ducanh2403/csa-prompt-full-karpathy-v175`
2. `vuthetam/mscoco-2014`
3. `ducanh2403/upt-prompts-full-all-actions-v2`
4. `ducanh2403/objectdetectionecache`

Dùng lại đúng200ảnh TRAIN/restval của audit vừa rồi. Không cần gắn output audit hoặc biết số Save Version. Notebook kiểm SHA rồi chỉ đọc metadata của200ảnh; không chép patch/feature hay tải ảnh. Nếu đã gắn output cũ chứa official annotation archive, có thể điền `ANNOTATION_SOURCE` để tái sử dụng; bỏ trống thì notebook tìm trong COCO input hoặc tải đúng archive đã khóa SHA.

Đầu ra phân biệt: lớp có trong GT, lớp được caption TRAIN nhắc, lớp/box có trong cache UPT, YOLO top150 và prompt cuối của M3. Có trace các lý do bị loại khi ghép Class+IoU, xung đột ROI và giới hạn slot. UPTcache đã được chọn lọc trước đó, nên không quy phần thiếu trước cache thành lỗi raw UPT.

Các từ được caption nhắc chỉ là tín hiệu chẩn đoán bằng từ điển COCO; không tự đưa caption hoặc GT vào prompt và không coi mọi GT là đối tượng bắt buộc phải mô tả. So box dùng matching một-một: một box dự đoán không được nhận công khớp nhiều GT. Không sinh caption, chạy model, train hay tính CIDEr/CHAIR.

Chạy xong gửi **`native_prompt_object_coverage_v1_review.zip`** trong Output. Giữ toàn bộ Output, nhất là `assets/annotations_trainval2014.zip` nếu đã tải. Giới hạn1h là mức dừng, không phải thời gian dự kiến. Không tự thử cơ chế mới sau audit.
