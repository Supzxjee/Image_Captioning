# Đổi trình bày theo PDF mẫu — 01/12/2026

Người dùng yêu cầu “trình bày như này” sau khi gửi PDF 1.+412.pdf. Chốt tạo bản LaTeX mới theo bố cục mẫu; giữ bản v1 và PDF tham khảo nguyên trạng. Tham khảo hình thức, không chuyển phương pháp/số liệu của tác giả khác thành kết quả của dự án.

Áp dụng Cambria, một cột, khổ 205 × 285 mm, lề 18 mm, thân 10 pt, tóm tắt 9 pt, tiêu đề 14 pt in hoa, mục La Mã, tiểu mục A/B/C, bảng có đường kẻ, caption nghiêng, số trang ở đầu. Không giả tên tác giả hoặc nhãn HUFLIT Journal of Science. Khối tác giả cấu hình được nhưng để trống, đầu trang đầu dùng “Bản thảo bài báo khoa học”. Không tự thêm nội dung tiếng Anh vì yêu cầu hiện tại là tiếng Việt.

Chỉ đổi định dạng và tham chiếu số mục sang La Mã; giữ công thức, số liệu, caption định tính, hình, tài liệu tham khảo, các giới hạn và kết luận. Thay đổi font máy Windows dùng Cambria có sẵn, không đóng gói font Microsoft; bản nguồn có fallback TeX Gyre Termes nếu máy/Overleaf chưa có Cambria. Biên dịch, render và rà từng trang trước giao PDF và ZIP mới. Không chạy mô hình/scorer/Kaggle.

## Điều chỉnh theo phản hồi trong lúc làm

Người dùng làm rõ: “k cần giống hết từ đầu đến cuối đâu chỉ là xem họ trình bày thôi”. Vì vậy mẫu chỉ là tham khảo cách tổ chức và giải thích, không phải yêu cầu sao chép template. Bỏ khoảng trống giữ chỗ tác giả khi chưa có thông tin; giữ lựa chọn một cột dễ đọc. Chỉnh lời văn theo vai trò → cơ chế → đầu ra, bổ sung đoạn dẫn M3/rerank và định nghĩa cấu hình; lược các câu giải thích kiểu trao đổi học tập. Bảng số, các công thức đã đánh số và giới hạn thực nghiệm giữ nguyên. Không sao chép nội dung khoa học của PDF tham khảo, không tự thêm thực nghiệm.

## V3 — đưa pipeline tổng quan đã duyệt vào bài báo

Người dùng xem pipeline gọn và yêu cầu “ok sửa lại bài báo nhé”. Thay duy nhất hình tổng quan bằng bản đã duyệt (PDF vector), cập nhật đoạn dẫn và caption để giải thích nhánh M1, prompt riêng ảnh, hai bộ nhớ và lựa chọn năm ứng viên. Giữ hình M3 chi tiết và phụ lục M1/M2. Không thay kiến trúc, công thức, số liệu hay kết luận. Biên dịch/rà bố cục lại toàn bộ PDF, xuất Downloads v3 và ZIP tự chứa; v1/v2 đã giao giữ nguyên.

Rà trang v3 phát hiện hình M3 nổi lên giữa đoạn giải thích kéo qua hai trang. Giữ hình M3 tại vị trí khai báo và dành đủ chỗ cho tiêu đề phần thực nghiệm; chỉ sửa phân trang, không đổi nội dung.
