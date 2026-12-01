PIPELINE TỔNG QUAN GỌN — BẢN ĐỀ XUẤT 01/12/2026

Mở Pipeline_overview.drawio trong diagrams.net để sửa các khối và đường nối.
SVG giữ text/path chỉnh được. PDF là vector, rộng169mm. PNG dùng xem nhanh.
Đây là hình mới để xem trước; chưa thay hình trong bản thảo đã giao.

Caption đề xuất:
Tổng quan hệ thống chú thích ảnh. M1 xây ngân hàng danh từ–động từ từ TRAIN;
M2 kết hợp ngân hàng với đặc trưng thị giác. M3 nhận prompt đối tượng–quan hệ
đã mã hóa cùng liên kết ROI để cập nhật bộ nhớ ảnh. Hai bộ nhớ đối tượng và
quan hệ vẫn được giữ riêng trong M2, M3 và decoder. Decoder sinh năm ứng viên
bằng beam search; reranking chọn caption cuối dựa trên điểm decoder, CLIP và
tính nhất quán đối tượng. Nhánh tạo prompt bao gồm UPT, ghép YOLO và mã hóa
chữ CLIP; chi tiết thể hiện ở hình M3 và phần phương pháp.

Các từ và kích thước kỹ thuật bên trong được lược khỏi hình tổng quan, không
thay đổi kiến trúc đã chạy. Không suy ra việc có TRAIN captions trong sơ đồ
là cần caption tham chiếu lúc suy luận. Không gọi mô hình đề xuất là CSA.

XML/SVG, endpoint và các tuyến được kiểm tra; PDF/PNG đã xem trực tiếp.
File draw.io chưa được mở thử thủ công trong ứng dụng diagrams.net.
