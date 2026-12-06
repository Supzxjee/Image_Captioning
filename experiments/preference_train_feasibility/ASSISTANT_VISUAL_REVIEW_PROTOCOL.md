# Đánh giá ảnh của trợ lý — v224

06/12/2026: người dùng yêu cầu “chấm đi” đối với200cặp đã khóa. Giữ nguyên mẫu200ảnh và vị tríA/B, không sampling/đổi gate/train. Đã thông báo trợ lý từng tiếp xúc khóa tự động trong audit: đây không phải người chấm mù độc lập hoặc human gold; người thứ hai50cặp vẫn phải là người khác chấm độc lập.

Trợ lý xem từng ảnh gốc/thumb đã nhúng trong trang primary và hai câuA/B, không dùng điểmCIDEr/CHAIR/khóa chosen trong lúc ghi phán đoán. Do tiếp xúc trước, vẫn ghi `prior_key_exposure=true`; không gọi bước này là khắc phục hoàn toàn thiên lệch.

Đánh giá chính: câu nào trung thực hơn về sự hiện diện/loại đối tượng có thể thấy trong ảnh. Chọn A/B khi một câu mắc lỗi đối tượng rõ và câu kia tốt hơn; tie khi hai câu ngang nhau về đối tượng (kể cả cùng lỗi), không chọn chỉ vì câu dài, nhiều thông tin hay CIDEr cao. Unclear khi ảnh nhỏ/che khuất/đối tượng khó phân biệt không đủ để quyết định. Chênh hành động, thuộc tính/màu/quan hệ ghi chú riêng, không tự biến thành cặp ảo giác đối tượng.

Mỗi mục lưu pair_id/image_id/choice/notes/confidence, dấu vết đã xem trang ảnh, không điền từ khóa tự động. Sau khi ghi đủ200, mới đối chiếu chiều ưu tiên tự động; phân loại nguyên nhân nhãn sai theo ảnh+khóa trong bước phân tích riêng. Không tự kết luận GT thiếu chỉ vì CHAIR cờ; cần đối tượng nhìn thấy rõ trên ảnh.

Contact sheets chỉ bố trí ảnh thật+A/B và số thứ tự để trợ lý xem; không vẽ lại/chỉnh nội dung ảnh, không chạy model/Torch/Kaggle/scorer. Zoom/crop ảnh hiện có nếu cần xem rõ. Dữ liệu đánh giá trợ lý lưu riêng, không sửa HTML/nhãn gốc của người chấm, không dùng làm50second-rater. Mọi tỷ lệ khớp chỉ là mô tả AI-assisted review, gate human vẫn PENDING đến khi có người xác nhận.
