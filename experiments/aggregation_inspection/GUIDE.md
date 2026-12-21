# Kiểm tra learned aggregation

Notebook: `M2_CE42_LEARNED_AGGREGATION_INSPECT_CPU_V2.ipynb` trong Downloads. Chạy Kaggle CPU (Accelerator None), Internet ON. Không cần Dataset ảnh, visual cache, prompt cache hay detector. Bật Secret codex hoặc KAGGLE_API_TOKEN có quyền đọc đúng source ducanh2403/2-vi-cai-kia-qua-nhieu/245. CHECKPOINT_ROOT để trống tải API exact best9, hoặc điền file/root đã mount; không fallback sang version khác.

Đầu ra report.html có đủ 300 dòng. Mỗi dòng gồm top10 theo trọng số aggregation, top10 theo cosine trong không gian Wb, entropy chuẩn hóa và tổng trọng số top10. CSV/JSON có số liệu để đọc lại. Hai file redundancy liệt kê mọi cặp prototype theo cosine và Jaccard top10. Tensor đầy đủ trong noun_aggregation.pt/verb_aggregation.pt được giữ ở Output, không đưa vào review ZIP.

Gửi m2_ce42_aggregation_inspection_v2_run1_review.zip để cùng đánh giá. Chưa gán sẵn nhãn “nhóm người”, “phương tiện”… để tránh chỉ chọn các nhóm đẹp. Top10 gần nhau không tự chứng minh một chủ đề, độ trùng không tự chứng minh các prototype vô dụng. Chưa phân tích tác động theo ảnh hay đóng góp nhân quả.

Đã kiểm tra syntax, hash, khóa nguồn, thứ tự/kích thước lemma và NumPy mock số học nhỏ. Chưa chạy Torch/model/checkpoint trên host theo AGENTS.md; người dùng thực hiện notebook CPU trên Kaggle.

V2 lưu normalization_diagnostic trước khi kiểm tra; giữ đầu ra FP32 gốc. Có thể tái dùng file best.bin trong /tmp của phiên còn mở qua CHECKPOINT_ROOT; nếu phiên kết thúc để trống tải lại đúng API.
