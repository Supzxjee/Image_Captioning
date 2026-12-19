# Quyết định sửa định tính

Theo yêu cầu người dùng, thay ví dụ ít khác biệt bằng một ca sửa loại đối tượng nhờ M2, một ca sửa lựa chọn ứng viên nhờ rerank, giữ một ca thất bại. Giữ nguyên toàn bộ bảng số liệu và phần khác. Chỉ dùng caption CE seed42 đã sinh; không sửa câu để tạo thành công. Kiểm tra trực tiếp ảnh gốc và SHA ảnh so với inference_inputs. Không chạy mô hình hay scorer.

Các ảnh chọn có chủ đích, không dùng để ước lượng tần suất cải thiện. Loại COCO18412: CHAIR hết cờ nhưng M2 mô tả sấy tóc trong khi ảnh chải tóc.
