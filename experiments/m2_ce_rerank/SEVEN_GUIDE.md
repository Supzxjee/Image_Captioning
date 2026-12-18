# Bảy tổ hợp điểm trên M2 CE seed42

Dùng M2_CE42_SEVEN_CPU_V2.ipynb, Kaggle Accelerator=None, Internet ON.
Gắn Dataset vuthetam/mscoco-2014, đường dẫn dataset_coco.json đã điền đầu cell cấu hình.
Không cần Secret, checkpoint, visual cache hoặc detection cache. Năm câu và thứ hạng của từng quy tắc được đóng gói từ đúng lượt CE v245 seed42, best9, beam TEST v248 và lượt rerank đã kiểm tra.

Notebook chấm D/C/O/DC/DO/CO/DCO, giữ tỷ lệ 3/4/3 rồi chuẩn hóa các nhánh đôi, hòa chọn beam sớm hơn. Xuất CIDEr, BLEU4, CHAIRs/i, đối tượng/câu, Recall trong result.json và metric riêng từng nhánh. CSV tóm tắt giữ bốn thước đo chính. D và DCO được đối chiếu với kết quả gốc121.41/123.41CIDEr. Không thay trọng số dựa trên TEST.

Output /kaggle/working/m2_ce42_seven_cpu. Gửi m2_ce42_seven_cpu_review.zip sau chạy. Giới hạn4h là stop cap, không dự báo thời gian.

Kiểm tra local35000lựa chọn/checksum/cell và scorer syntax PASS. Chưa chạy bộ chấm CPU/GPU, không huấn luyện. Phân tích định tính CE42 đã kiểm tra ảnh bằng SHA và xem ảnh gốc, lưu Dinh_tinh_M2_CE42.pdf cùng LaTeX ZIP. Toàn bộ kết quả SCST cũ giữ làm lịch sử, không dùng thay CE trong bảng đang chờ.

V2 sửa metadata object_mentions của D/DCO. Các kiểm tra lịch sử vẫn được giữ. Dùng phiên mới hoặc đường dẫn OUTPUT mới nếu phiên cũ còn thư mục Output. Đây chỉ là lượt chấm CPU.
