# Bản thảo theo dàn ý 09/12/2026

Theo yêu cầu người dùng: viết tiếng Việt bằng LaTeX dựa trên dàn ý được gửi; giữ layout hiện có và tên bài; tác giả để trống như yêu cầu trước. Mở lại Tóm tắt, I/II, trích dẫn và tài liệu tham khảo theo dàn ý mới, thêm hai thuật toán. Giữ sáu công thức cốt lõi, bốn hình. Bảy bảng gồm so sánh công bố, SCST cùng seed43, phân nhóm detector, thành phần/độ bao phủ, bảy chính sách rerank và VALID, ba seed, chi phí.

Kết quả chưa có để trống, không dùng VALID thay TEST hoặc dùng baseline SCST seed42 thay seed43. Số liệu công bố chỉ từ hàng tác giả gốc đã xác minh; bỏ trống tham số/CHAIR hoặc giai đoạn không được báo cáo. Không gọi nhóm593 hoàn toàn sạch: đó là val2017, không nằm trong train2017 nhưng có thể dùng validation detector. Không gọi VALID v229 là bằng chứng chọn trọng số ban đầu trước TEST. TEST đã quan sát để báo cáo tuần, không suy mọi thiết kế được chọn bằng TEST.

Chỉ biên tập bài, lấy số liệu đã chấm và kiểm metadata; không chạy model/Torch/scorer/Kaggle hay mở thí nghiệm mới. Không sửa bản v17. Kết quả còn thiếu gồm baseline SCST43, TEST baseline CE43/44 và M2 CE43/44, kiểm định SCST43 và các đo FLOPs/độ trễ chưa có.
