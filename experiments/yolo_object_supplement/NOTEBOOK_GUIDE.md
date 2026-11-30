# Thử bổ sung đối tượng YOLO vào prompt — VALID1000

**Chọn GPU T4 x2, bật Internet. Không train, không chạy TEST.** GPU0 sinh caption với prompt gốc, GPU1 dùng cùng trọng số với prompt được bổ sung. Hai nhánh độc lập, không DDP.

Gắn4Dataset, đường dẫn đã điền:

1. `ducanh3/csa-scst-full-karpathy-cache-v1`
2. `vuthetam/mscoco-2014`
3. `ducanh2403/csa-prompt-full-karpathy-v175`
4. `ducanh2403/objectdetectionecache`

Bật Secret **`codex`** hoặc **`KAGGLE_API_TOKEN`** có quyền đọc notebook của Ngân. Notebook tải đúng `ducanh3/notebook7bc83c4c76/version202` và kiểm SHA; không cần gắn output mới. Nếu đã gắn đúng checkpoint export, điền `CHECKPOINT_ROOT`; không dùng bản best CE hay checkpoint khác.

Model, cap8 và mọi slot/quan hệ cũ giữ nguyên. Chỉ thêm tối đa2lớp YOLO chưa có, confidence≥0,70, vào slot còn trống; bỏ box gần trùng với IoU≥0,80. Chỉ dùng embedding đã có trong native175, không chạy CLIP mới. GT/caption tham chiếu không dùng chọn slot. COCO JPEG chỉ được mở header để biết kích thước, không trích feature hoặc copy ảnh.

Dùng đúng1000VALID đã khóa từ pilot trước. Chấm BLEU1/4,ROUGE-L,CIDEr,CHAIRs/i,Recall và độ dài; lưu per-image và khoảng tin cậy. METEOR/SPICE để sau nếu có tín hiệu. Điểm CIDEr subset1000 không so trực tiếp với TEST5000.

Tái dùng VALID cache, không stage TRAIN hoặc copy patch lớn. Giới hạn2h là mức dừng cả notebook, không phải ETA hay dự báo quota. Nếu lỗi, gửi ZIP và giữ nguyên Output; không tự chạy lại model. Không cài lại Torch theo phỏng đoán.

Chạy xong gửi **`yolo_object_supplement_valid1000_run1_review.zip`**. Đây là can thiệp lúc suy luận; kết quả âm chưa chứng minh retrain với nguồn prompt mới cũng thất bại. Không tự mở train/TEST sau lượt này.
