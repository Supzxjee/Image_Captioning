# M2 · khảo sát bảy tổ hợp điểm

Mở M2_SCST43_SEVEN_CPU.ipynb trên Kaggle, Accelerator None và Internet ON. Chỉ gắn Dataset vuthetam/mscoco-2014. Không cần checkpoint, detection cache hoặc Secret. Dữ liệu lựa chọn đã đóng gói từ đúng lượt SCST mới, nguồn CE v232.

Notebook chấm CIDEr, BLEU-4, CHAIRs và CHAIRi cho D, C, O, D+C, D+O, C+O và D+C+O. Hai tổ hợp D/DCO phải khớp kết quả gốc. Trọng số nhánh đôi giữ tỷ lệ 3/4/3 rồi chuẩn hóa. Không dùng kết quả TEST để đổi công thức đã chọn.

Gửi m2_scst43_seven_cpu_review.zip sau chạy. Giới hạn 4 giờ là cap, không phải dự báo thời gian. Nếu lỗi, giữ toàn bộ Output.

Kiểm tra local đã đối chiếu 35.000 lựa chọn, checksum, source và cú pháp cell. Chưa chạy bộ chấm CPU hoặc mô hình, theo AGENTS.md. Phần định tính đã kiểm tra ảnh gốc và so SHA với input của lượt TEST.

File Cap_nhat_M2_dinh_tinh.pdf và ZIP LaTeX là phần cập nhật kết quả/định tính để đưa vào bài. Chưa thay toàn bộ bản thảo cũ trong lúc chờ bảng ablation mới.
