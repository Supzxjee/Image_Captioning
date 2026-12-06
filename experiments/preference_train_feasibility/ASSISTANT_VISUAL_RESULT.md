# Đánh giá ảnh của trợ lý: 200 cặp TRAIN v224

Hoàn tất ngày 07/12/2026 sau yêu cầu “chấm đi”. Giữ nguyên mẫu 200 ảnh đã khóa, mỗi ảnh một cặp, từ output `ducanh3/notebook7bc83c4c76/224`, checkpoint Full v202. Đã xem 34 trang ảnh và phóng riêng 10 trường hợp. Nhãn được đóng băng trước lần đối chiếu khóa hiện tại.

**Trợ lý từng tiếp xúc khóa tự động trong lần audit trước. Đây là đánh giá bằng ảnh của trợ lý, không phải người chấm mù độc lập, nhãn chuẩn của con người hoặc người chấm thứ hai.** Nhãn ban đầu, trang chấm mù gốc và mẫu người chấm thứ hai không bị thay đổi.

| Đối chiếu lựa chọn trợ lý với nhãn tự động | Số cặp | Tỷ lệ trên 200 |
|---|---:|---:|
| Cùng chiều | 90 | 45,0% |
| Ngược chiều | 4 | 2,0% |
| Hai câu tương đương về đối tượng | 63 | 31,5% |
| Không đủ bằng chứng để chọn | 43 | 21,5% |

Trong 94 cặp có lựa chọn rõ ràng, 90 cặp cùng chiều (95,74%). Tỷ lệ có điều kiện này không thay thế 90/200 trong ngưỡng đã đăng ký. Không thể gọi 110 cặp còn lại là nhãn sai: 106 cặp tương đương/không rõ chưa xác nhận được chiều ưu tiên. Ngưỡng chất lượng bằng người chấm độc lập **chưa được đánh giá**; ngưỡng quy mô khảo sát vẫn không đạt như RUN1_RESULT.

## Phát hiện qua ảnh

- Cả 9 cặp có cờ `orange` trong mẫu được chấm tương đương: màu cam không tự xác nhận sự xuất hiện của quả cam.
- Ba trường hợp `truck bed` cho thấy việc ánh xạ riêng từ `bed` có thể hiểu sai cụm chỉ thùng xe. Các trường hợp gấu đồ chơi/hình biểu diễn cũng cần quy tắc từ vựng nhất quán.
- Trong 73 cặp có cờ dining table, có 24 cùng chiều, 24 tương đương và 25 không rõ. Quầy, kệ, bàn và mặt đỡ bị cắt khỏi ảnh thường không đủ bằng chứng để khẳng định cặp đúng/sai.
- Một số câu cùng mắc lỗi: #46 cùng nói skateboard trong khi ảnh là trượt patin; #87 cùng hiểu hộp sữa thành vật khác. Tương đương không có nghĩa cả hai đúng. Một lựa chọn cùng chiều cũng không xác nhận câu chosen đúng toàn bộ về hành động, thuộc tính, vị trí hoặc ngữ pháp.
- Bốn cặp ngược chiều cần người dùng kiểm tra trước: #69 COCO 441921, #92 COCO 319818, #116 COCO 568604, #145 COCO 239757. Đây là phán đoán của trợ lý, chưa phải bằng chứng chắc chắn nhãn tự động sai.

## Khuyến nghị

Chưa dùng trực tiếp toàn bộ 857 cặp để huấn luyện DPO/SimPO. Ưu tiên người dùng kiểm tra nhận xét, sau đó đề xuất sửa bộ tạo nhãn **TRAIN** đối với từ đa nghĩa, cụm danh từ và câu cùng sai trước khi tăng nguồn ứng viên/GPU. Đây là đề xuất, chưa triển khai bộ lọc mới. Giữ nguyên bộ CHAIR chính thức và quy trình đánh giá các mô hình; không sửa điểm đánh giá lịch sử theo bộ lọc TRAIN mới.

Hai file tại Downloads: `PREFERENCE_TRAIN5000_V224_ASSISTANT_REVIEW.html` có đủ 200 ảnh, lựa chọn và nhận xét; `PREFERENCE_TRAIN5000_V224_ASSISTANT_LABELS.json` lưu nhãn trợ lý. HTML cho phép sửa và tích từng mục đã kiểm, rồi xuất JSON riêng. Tất cả ô xác nhận người dùng ban đầu đều chưa tích. Bản gốc không bị ghi đè; lượt này không thay thế 50 cặp của người chấm thứ hai.

## Kiểm tra và lưu vết

12 kiểm tra cấu trúc, phạm vi, SHA, nhãn, provenance và cú pháp JavaScript PASS. Kiểm tra trình duyệt: 200/200 ảnh tải được, 200 lựa chọn và ghi chú đã điền; ô xác nhận chuyển 0→1→0 đúng. Trang có thể mở từ file HTML độc lập, ảnh đã nhúng. Không chạy model, Torch, notebook Kaggle, Java hay scorer; không dùng thêm GPU.

Đã ghi riêng kết quả vào `Kết quả mới!A658:E668`, đọc lại 22 ô có nội dung khớp chính xác và kiểm tra WRAP. Trang tính mở đúng vùng qua hộp tên, nhưng ảnh chụp vẫn ở các hàng trước nên chưa xác nhận bố cục trực quan phần mới. Xem `ASSISTANT_VISUAL_SHEET_RECEIPT.json`.

Nguồn chi tiết: `ASSISTANT_VISUAL_LABELS.json`, `ASSISTANT_VISUAL_FREEZE.json`, `ASSISTANT_VISUAL_RESULT.json`, `ASSISTANT_VISUAL_DELIVERY.json`. Không sửa bản thảo bài báo hoặc báo cáo Word.
