# Khảo sát cặp ưu tiên từ Full v202 — 5.000 ảnh TRAIN

**Không huấn luyện.** Sinh 5 ứng viên/ảnh từ đúng v202, chấm CIDEr/CHAIR, thống kê cặp và tạo trang chấm mù. Kết quả khảo sát không chứng minh DPO/SimPO cải thiện mô hình.

Kaggle: chọn **GPU T4 x2**, Internet ON. Notebook dùng hai GPU chia ảnh độc lập, FP32; không train hoặc DDP. Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc notebook `ducanh3/notebook7bc83c4c76` v202. Không gửi/dán token vào code/chat. Nếu gắn đúng file export v202, điền `CHECKPOINT_ROOT` để bỏ tải API.

Chỉ cần hai Dataset:

1. `ducanh3/csa-scst-full-karpathy-cache-v1`: toàn bộ patch/bank/prompt/ROI cache TRAIN và tài nguyên scorer đã dùng trước.
2. `vuthetam/mscoco-2014`: `dataset_coco.json` và ảnh để chấm thủ công. Không cần thêm cache TEST, YOLO detections hoặc prompt Dataset riêng.

Ô cấu hình đầu chứa các đường dẫn đã điền. `ANNOTATION_SOURCE` có thể để trống: tìm/download đúng archive COCO instance đã khóa SHA. `WALL_HOURS=4` là cap dừng, không phải thời gian dự đoán hay quota tính phí. User báo tài khoản còn30h; khảo sát không sử dụng toàn30h. Có log30s và lưu partial; không tự restart.

Notebook khóa5000TRAIN IDs trước model. Dùng toàn bộ TRAIN refs để tính IDF một lần, nên CIDEr ở khảo sát này không đồng nhất tuyệt đối với TEST-IDF trong bài. CHAIR cache được đối chiếu hợp instance+mọi refs; cờ tự động không phải kết luận người chấm.

Chạy **Run All / Save Version**. Sau khi xong, tải `preference_train5000_v202_run1_review.zip`, đồng thời giữ toàn bộ Output. Không dùng ZIP review thay cho cache đầy đủ để recovery: ZIP không gồm trọng số, DF nén, Java hay patches.

Các kết quả chính:

- `statistics.json`, `DECISION.md`: funnel, tỷ lệ cờ top1/pool5 riêng, số ảnh có cặp, độ dài/lớp đối tượng, gate quy mô; kết luận còn chờ người chấm.
- `candidates_rank0/1.jsonl`, `candidates_scored.jsonl`, `pairs_all.jsonl`, `pairs_representative.json`.
- Mở `review_primary.html` trên máy để chấm200 cặp (nếu đủ). Ảnh đã nhúng, không cần tải ảnh từ Internet. Không mở `manual_key_DO_NOT_SHOW.json` trước chấm.
- Người chấm thứ hai chỉ nhận `review_second_rater.html` (50 cặp), không xem nhãn người đầu. Hai trang xuất JSON riêng. Trường hợp tương đương/không rõ vẫn nằm trong mẫu số.
- Khi có nhãn: `python source/manual_review.py analyze OUTPUT PRIMARY_LABELS.json --second SECOND_LABELS.json`. Đây là đếm nhãn CPU, không chạy model. Gate số không tự cho phép train; cần xem shortcut và nhãn sai.

Nếu lỗi sau sinh ứng viên, giữ **toàn Output** để chuẩn bị chấm lại CPU; không chạy lại inference trước khi xác định dữ liệu đã lưu. Không đổi threshold/checkpoint/mẫu theo kết quả rồi gọi đó là quyết định có trước.
