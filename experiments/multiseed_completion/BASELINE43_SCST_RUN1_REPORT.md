# Baseline seed 43 + beam SCST: kiểm tra lượt gửi ZIP

Lượt này dừng ở pha `source`, chưa tải checkpoint thành công và chưa chạy SCST/VALID/TEST. Không có kết quả mới để so sánh với Full. Nguồn CE đã đặt đúng `ducanh2403/baseline-ce-seed43-fresh-ce10/2`.

Lỗi tại `ce_binding.obtain`: không đọc được Secret Kaggle có giá trị, hoặc Secret không rỗng đầu tiên bắt đầu bằng `sk-` và bị từ chối vì đó không phải loại token được chấp nhận. ZIP không cho biết chính xác trường hợp nào. Không có bằng chứng lỗi trọng số, GPU hoặc học không hội tụ.

Sửa trong notebook Kaggle: Settings/Add-ons → Secrets, bật quyền sử dụng Secret `codex` hoặc `KAGGLE_API_TOKEN` chứa Kaggle API token có quyền đọc nguồn CE. Nếu `codex` đang chứa key LLM, sửa/không bật Secret đó; helper hiện ưu tiên giá trị không rỗng đầu tiên. Không dán key vào code/chat. Nếu tài khoản chạy không có quyền đọc notebook nguồn, cấp quyền hoặc gắn nguyên thư mục Output CE rồi đặt CHECKPOINT_ROOT.

Sau khi sửa Secret, dùng lại notebook V2 đã sửa định dạng source; không cần resume SCST vì chưa có update nào được thực hiện. Giữ recipe hai epoch, seed và checkpoint CE best8 như đã chốt. Không cần số Save Version cho checkpoint mới vì lượt này chưa tạo checkpoint.

Kiểm tra local chỉ dùng stdlib: toàn bộ source hash khớp receipt và payload bản giao; status/source/absence artifacts khớp lỗi. Không chạy model, Torch, scorer hoặc Kaggle. Chi tiết trong BASELINE43_SCST_RUN1_AUDIT.json.
