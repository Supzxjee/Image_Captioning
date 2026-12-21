# Khảo sát learned aggregation

Người dùng đồng ý kiểm tra các vector đại diện có hình thành nhóm ngữ nghĩa hay không. Đọc đúng M2 CE42 v245 best9, không train, không caption inference, không dùng ảnh TEST để chọn cấu hình. Chạy CPU trên Kaggle do người dùng thực hiện; host chỉ static/metadata và mock số học nhỏ.

Với bank B, code gốc tính A=softmax_rows(MLP(Wa B)); Z=Wb B; P=A^T Z. Xuất đủ 150 vector mỗi nhánh: top10 theo A, top10 theo cosine(P,Z), entropy chuẩn hóa, exp(entropy), top10 mass, và độ tương đồng giữa các prototype. Giữ nguyên thứ tự lemma từ bank_words_corrected.json đã khóa SHA; không sắp lại bank theo chữ cái. Kiểm tra shape, finite, tổng trọng số và công thức đầu ra với SemanticAggregation gốc.

Không gọi các vector là chủ đề chỉ vì vài top10 có vẻ đẹp; xem toàn bộ danh sách và độ dư thừa. Cosine dùng Z, không dùng trực tiếp B vì Wb đã đổi hệ tọa độ. Đây là phân tích checkpoint ở mức toàn ngân hàng, chưa đo ảnh cụ thể dùng prototype nào hay chứng minh ảnh hưởng nhân quả đến caption.

## V2 sau lỗi V1
V1 dừng tại kiểm tra tổng softmax atol2e-6, chưa có bảng phân tích. Log không ghi độ lệch nên chưa xác nhận nguyên nhân số học. V2 giữ nguyên A/P gốc, ghi sai số tổng FP32 và FP64 reduction, so từng phần tử với softmax FP64 trên cùng logits (rtol1e-4,atol1e-8), thêm chặn sai tổng1e-4. Không bỏ kiểm tra axis hay normalize lại để ép đạt. NumPy mock sai số3e-6 được chấp nhận; sai axis và phần tử hỏng bị từ chối. Chưa chạy checkpoint thật.
