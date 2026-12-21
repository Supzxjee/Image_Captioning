# Khảo sát truy hồi khái niệm trên Karpathy VALID

Người dùng chốt kiểm tra trước train. Không thay kiến trúc, không train, không dùng TEST. 5.000 ảnh Karpathy val, đúng dataset_coco.json khóa SHA. Global CLIP B/16 projected512 + L2, không lấy trung bình patch. Bank noun/verb từ checkpoint CE42v245best9 (khóa SHA) và lemma corrected nguồn TRAIN, đúng thứ tự. Cùng revision CLIP57c216…, kiểm tra tái mã hóa mẫu prompt so với vector bank để chặn lệch không gian.

Reference: hợp các lemma duy nhất trên tất cả caption tham chiếu mỗi ảnh; spaCy3.8.11/en_core_web_sm3.8.0, NOUN+PROPN/VERB (không AUX), NFKC/lower/ASCII letters và sửa riding/rides rid→ride đúng M1. Không áp tần suất5 vào VALID vì sẽ bỏ mục tiêu hiếm; chỉ tính độ bao phủ bank riêng.

Quét noun K16/32/64/128, verb K8/16/32/64, cosine exact trên toàn bank. Báo micro và macro recall có điều kiện lemma nằm trong bank; recall trên toàn bộ lemma; độ bao phủ bank; tỷ lệ khớp reference trong topK (không gọi là độ chính xác đối tượng thật). Macro loại ảnh không có lemma tham chiếu trong bank và báo số ảnh bị loại. Micro đếm cặp ảnh–lemma duy nhất, không đếm số lần lặp ở5caption.

Không tự chọn K theo TEST hay đặt ngưỡng sau khi xem số. K64/32 là đề xuất khởi đầu, chưa tối ưu. Xem đường recall/nhiễu và mẫu ảnh ngẫu nhiên20ảnhseed42 trước quyết định train. Ghi thêm baseline từ tần suất TRAIN topK để kiểm tra truy hồi ảnh có hơn prior ngôn ngữ không. Lưu global vectors, bank vectors, imageSHA/cohort/refs/retrieval để dùng lại mà không mã hóa ảnh lại. Không coi recall cao là chứng minh caption tốt hơn.

User chạy Kaggle GPU mộtT4 (nếu chọnT4x2 chỉ dùngGPU0); agent không chạy mô hình local. Static và mock số học trước bàn giao.
