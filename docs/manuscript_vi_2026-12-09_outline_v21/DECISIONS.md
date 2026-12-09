# V21 — dàn ý mới nhất ngày 09/12/2026

Chỉ so sánh công bố sau CE: Barraco, RORPCap, RACap, VRST; hai dòng đề xuất dùng trung bình ba seed. SmallCap/ViPCap vẫn ở giới thiệu và liên quan nhưng viết ngắn; bỏ OSIC khỏi bản này. SCST là phân tích xu hướng nội bộ. Bảng 2 thêm baseline SCST seed43 vừa xác nhận bên cạnh chuỗi Full CE/SCST1/SCST2/rerank; không thêm phép kiểm định thứ sáu hoặc so sánh SCST với bài khác.

Theo dàn ý, hợp nhất đúng năm phép kiểm định vào một họ Holm trong bài: Baseline–Full CE, M2–Full CE, DC–DCO CE, DC–DCO SCST, Full–rerank SCST. Tính lại từ b/c đã lưu, không thay số raw p/historical protocol. Đây là thay đổi phạm vi hiệu chỉnh ở lần biên tập này, không giả định đã đăng ký trước khi xem kết quả.

Độ bao phủ zero-text lấy từ câu/CHAIR đã lưu: đối chiếu ID/flags/counts/recall; không chạy lại model/scorer. Chi phí chưa đo thì bỏ cột GFLOPs theo dàn ý, không điền số giả. Hai thuật toán thu gọn và đặt cạnh nhau. Giữ hình, tiêu đề, tác giả trống và chú thích về giới hạn; không có phần phân nhóm detector. Kết quả chưa có khác vẫn dấu –. Bản v20 giữ nguyên. Không chạy Torch/model/Kaggle/scorer, không tự thêm thí nghiệm.
