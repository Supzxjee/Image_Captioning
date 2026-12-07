# Kiểm tra nguồn huấn luyện detector và giao ảnh — 07/12/2026

Theo yêu cầu người dùng: truy cache YOLO đang dùng trong Full v202, checkpoint/nhà phát hành và tập detector được huấn luyện; đối chiếu ID Karpathy TEST đã khóa với COCO train2014 và train2017. Chỉ đọc mã, metadata, danh sách ảnh và tài liệu chính thức. Không chạy mô hình, Torch hoặc notebook Kaggle. Không sửa bản thảo hoặc điểm đánh giá.

Không suy tên/phiên bản YOLO từ schema 80 lớp, confidence hoặc chất lượng detection. SHA cache cố định không thay thế SHA checkpoint. Nếu chưa tìm được producer/checkpoint, ghi nguồn detector chưa xác minh, và trình bày giao ảnh theo từng giả định tập huấn luyện, không khẳng định detector đã thấy ảnh đó.

So ID số nguyên COCO, không so tên có tiền tố năm. Lưu danh sách giao/không giao và hash nguồn, kiểm tra số ảnh, trùng ID, train/val rời nhau, nguồn Karpathy TEST khớp đúng 5.000 ID pipeline. Phân biệt ảnh và nhãn box đã thấy ở detector với caption tham chiếu dùng để học decoder; không tự suy độ lớn thiên lệch kết quả từ số ảnh giao.

## Bổ sung nguồn sau kiểm tra sơ bộ

07/12: người dùng xác nhận detector là YOLOv8m, dùng pretrained COCO, không huấn luyện/fine-tune lại. Ghi nguồn này trong DETECTOR_PROVENANCE.json, đối chiếu tài liệu Ultralytics và coco.yaml chuẩn. Không đổi nó thành xác minh SHA file checkpoint thực tế: JSON detection không chứa tên/hash trọng số và chưa có file đã dùng để kiểm tra. Giữ riêng kết quả giao tập ID đã tính độc lập với thông tin người dùng bổ sung.
