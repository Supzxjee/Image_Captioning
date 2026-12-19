# Ba hình thử theo mẫu người dùng

Quyết định: dùng màu xanh cho CLIP cố định, cam cho khối học được, xanh lá cho kho dữ liệu; mũi tên liền và khung offline có nhãn. Không đưa M3 hoặc semantic retrieval của hình mẫu vào mô hình hiện tại.

- 01_pipeline: tổng thể không ghi nhãn M1/M2; một kho Semantic bank chứa Bn và Bv.
- 02_M1: chuẩn bị offline, ví dụ caption/prompt minh họa cơ chế, không phải dự đoán đã kiểm chứng.
- 03_M2: learned aggregation, cosine reweighting, hai khối đối tượng và một khối quan hệ; T1 truyền sang khối đối tượng 2; Vo/Vr riêng. Các FFN gồm liên kết dư và LayerNorm như bài, ký hiệu trong hình được rút gọn.

Nguồn nội dung: NVSA-Cap_v18/main.tex, m1.tex, m2.tex. Phong cách lấy từ hai ảnh tham khảo người dùng gửi. Bản thử riêng, chưa thay hình trong bài báo.

Chỉnh file .tex rồi biên dịch bằng Tectonic. build.py tái tạo cả ba hình. PDF giữ đường và chữ dạng vector, ảnh đầu vào là bitmap. Đã biên dịch và xem PNG, rà nối nhánh và nhãn, không chạy mô hình.

Theo sửa mới nhất: gộp toàn bộ biểu diễn noun/verb vào một ô kho, M1 một luồng, M2 vẫn hai nhánh aggregation với tham số độc lập. Đây chỉ là gộp cách trình bày, không đổi phép tính. Đã render và xem cả ba hình.
