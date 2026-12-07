# Việc6 — độ bao phủ đối tượng, 08/12/2026

Người dùng yêu cầu tính từ caption/CHAIR TEST đã lưu, không model/scorer local, không GPU. Nhóm kiến trúc CE seed42: baseline matched decoder3, M2-only, Full. Nhóm rerank: Full CE seed43 v179 và SCST2 seed43 v202; D/O/DO/DCO từ output226, cùng5 ứng viên/checkpoint. Không gộp khác seed thành đối chứng nhân quả.

Trước khi tính: object mentions/caption = tổng độ dài mscoco_generated_words/N (có lặp); unique classes/caption = trung bình số lớp trong set từ này. Không gọi đây là số cá thể vật lý được nhận diện. True unique = |generated set ∩ GT set|. Micro recall = tổng true unique / tổng GT unique (giống phép đo đã dùng ở VALID); báo thêm mean per-image recall để tránh mơ hồ. GT theo CHAIR có instance annotation và caption reference, không YOLO. Đồng thời báo CHAIRs/i, số nhắc đúng, độ dài câu whitespace, tỷ lệ câu không có từ đối tượng để nhận diện caption chung chung.

Đối chiếu O với D và DCO trong mỗi checkpoint: số nhắc giảm bao nhiêu, true unique/recall giảm hay tăng, paired count giảm/giữ/tăng. Kết quả mô tả quan sát, không đủ quy nguyên nhân toàn bộ CHAIR giảm cho độ dài/ít đối tượng; không tuning hoặc đổi mô hình. Giữ giới hạn lexicon CHAIR/đa nghĩa/chú giải thiếu, YOLO train overlap4407/val593 và TEST exposure. Có thể phân rã số liệu theo hai nhóm đã khóa, không mở quyết định mới.

Kiểm tra SHA từ receipts cũ, cùng5000IDs/GT/caption linkage; tái lập CHAIRs/i đã audit. Xuất CSV/JSON/report, cập nhật Sheet và repo; không tự sửa bản thảo.

Ghi nhận khi kiểm tra denominator: có34/5000 ảnh không có lớp GT theo CHAIR. Không bỏ các ảnh này khỏi bảng/CHAIR; micro recall giữ tổng đúng/tổngGT; macro recall chỉ tính4966 ảnh GTkhác0 để tránh0/0. Quy tắc này giải quyết denominator thiếu, không đổi lựa chọn mô hình hoặc chính sách.
