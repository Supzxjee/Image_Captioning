# Kết quả aggregation CE42 v245 best9

Lượt CPU hoàn tất, đúng SHA checkpoint và toàn bộ mã đóng gói V2. Audit 300 dòng, 22.350 cặp prototype, tổng trọng số top10 và các thống kê tổng hợp. Không chạy lại mô hình trên host.

| Chỉ số | Noun | Verb |
|---|---:|---:|
| Số lemma | 5.269 | 1.594 |
| Số prototype | 150 | 150 |
| Entropy chuẩn hóa trung bình (1 = đều) | 0,999983 | 0,999989 |
| Số lemma hiệu dụng trung bình | 5.268,23 | 1.593,87 |
| Tổng trọng số top10 | 0,2009% | 0,6525% |
| Top10 nếu phân bố đều | 0,1898% | 0,6274% |
| Cosine trung bình giữa prototype cùng nhánh | 0,999877 | 0,999913 |
| Cosine nhỏ nhất giữa prototype cùng nhánh | 0,999512 | 0,999745 |

Trọng số gần đều, đầu ra gần đồng hướng. Trong cả hai nhánh, top1 theo cosine là cùng một lemma cho toàn bộ 150 prototype. Một số top10 theo trọng số có liên hệ ngữ nghĩa (ví dụ cake/glaze/crumble/chocolate), nhưng top10 chỉ giữ khoảng 0,2%/0,65% khối lượng nên không đại diện cho một nhóm tập trung. Không gọi mỗi prototype là một chủ đề riêng. Kết quả gợi ý thiếu đa dạng/collapse về hướng của prototype ở checkpoint này, không chứng minh các vector bằng nhau, toàn bộ M2 vô ích hay các sai khác nhỏ không có tác dụng downstream.

Lỗi V1 đã được xác định: sai số tổng lớn nhất của nhánh noun là 3,5763e-6, vượt ngưỡng 2e-6; mỗi trọng số lệch softmax FP64 tối đa 7,25e-10 (verb 1,08e-9). Đây là sai số FP32 của chuẩn hóa, không phải chọn sai trục. V2 giữ nguyên A/P, không normalize lại để ép đạt.

Khuyến nghị: sửa cách diễn giải learned aggregation trước; chưa thêm regularizer hay train lại. Bước chẩn đoán tiếp theo có thể đo norm/phần dư sau trừ trung bình, so với checkpoint khởi tạo và kiểm tra độ nhạy downstream khi thay 150 prototype bằng trung bình. Đây là kế hoạch chưa được duyệt/chưa chạy, không coi kết quả hiện tại là bằng chứng nhân quả. Cần tensor .pt đã giữ ở Output nếu phân tích thêm norm/rank; review ZIP hiện không chứa các tensor đó.
