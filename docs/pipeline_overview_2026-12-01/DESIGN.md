# Pipeline tổng quan gọn cho bài báo

Người dùng đề nghị chỉnh pipeline cho phù hợp sau khi so hình tổng quan trong PDF mẫu. Bản này chỉ là hình mới để xem; không tự thay hình trong bản thảo LaTeX đã giao. Các hình M1/M2/M3 chi tiết được giữ nguyên.

Thông điệp: ảnh đi qua mã hóa thị giác → M2 → M3 → decoder → reranking; M1 cung cấp ngân hàng cho M2, prompt riêng ảnh và liên kết ROI cấp vào M3. Reranking còn nhận ảnh và nhãn YOLO. Đây là cùng kiến trúc đã chạy, không phải mô hình mới.

Chọn năm khối chính trên một hàng, hai nhánh ngữ nghĩa phụ; bỏ token, kích thước tensor, attention, phép chiếu, word embedding, softmax, beam search khỏi hình tổng quan. Decoder vẫn sinh năm ứng viên bằng beam search; giải thích trong caption/văn bản. Hai bộ nhớ đối tượng/quan hệ tiếp tục được giữ riêng trong M2/M3/decoder, dù ở hình tổng quan được biểu diễn bằng một đường dữ liệu giữa các module, không có phép nối hai bộ nhớ.

Tham khảo trực tiếp sơ đồ tổng quan trong PDF người dùng gửi và hình MaskGCT (05) của skill academic-diagram: mạch ngang, nhánh nhập gần khối sử dụng, màu nhạt và connector ngắn. Không sao chép nội dung khoa học của hai bài. Chỉ nhấn M3 bằng màu cam nhạt; mũi tên thẳng hoặc gấp vuông, không cong. Không thêm frozen/trainable, kích thước hay ghi chú huấn luyện lên hình.

Nguồn hình ảnh: input_image_I.jpg đã dùng trong bộ pipeline trước. Đầu ra editable draw.io/SVG, PDF vector và PNG. Kiểm tra từng connector và chữ ở bề rộng bài báo 169 mm. Không chạy mô hình/scorer/Kaggle; không thêm thử nghiệm hoặc Sheet.

## Đã duyệt và tích hợp

Sau khi xem PNG, người dùng yêu cầu “ok sửa lại bài báo nhé”. Ngày01/12 đã đưa đúng PDF vector của hình này vào Hình1 của bản thảo đang dùng, xuất Downloads Bai_bao_chu_thich_anh_v3.pdf cùng ZIP LaTeX v3. Các ghi chú chưa thay bản thảo ở trên là trạng thái lúc tạo bản xem trước. Hình và kiến trúc không đổi.
