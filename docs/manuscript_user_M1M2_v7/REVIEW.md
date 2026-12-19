# Điểm cần rà trước khi nộp

- Phạm vi đóng góp: mô tả rõ phần tổ chức/tích hợp/đánh giá của bài và đối chiếu CSA-Net; các câu khẳng định khoảng trống như “hầu như chưa” cần nguồn và phạm vi rõ. Chưa xác minh lại thư mục công trình trong lượt sửa này.
- YOLO pretrained COCO: bản v6 chưa trình bày giới hạn giao ảnh detector train2017/Karpathy TEST. Cần dẫn lại audit đã có và phân biệt kết quả captioner không detector với kết quả reranker. Không suy ra tính nhất quán detector là xác nhận ảnh không ảo giác.
- Thống kê: phương pháp nói dùng Holm nhưng các p thực nghiệm ghi chưa hiệu chỉnh. Cần thống nhất họ kiểm định và cách báo cáo; không gọi chênh CHAIRs cơ sở/M2 có ý nghĩa với p=0.1266.
- Ảnh/tiểu sử tác giả còn placeholder; bổ sung nếu mẫu tạp chí yêu cầu.
- Không bắt buộc thêm thí nghiệm GPU cho việc thay ví dụ định tính. Dữ liệu hiện có đủ để trình bày bài; đánh giá mức mới cần dựa vào đối chiếu công trình liên quan, không chỉ độ đầy đủ của bảng.
