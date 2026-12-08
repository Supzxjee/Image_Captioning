# V19 — biên tập theo phản hồi

Giữ v18 nguyên vẹn. Giảm rào đón, chuyển giới hạn vào một đoạn cuối 4.4; chuyện TEST đã quan sát chỉ nhắc một lần ở 4.2. Giữ số liệu và CI/p trong kết quả. Tóm tắt bổ sung CE Baseline–Full và p Holm, phân biệt SCST và M3.

Bảng 1 thêm CE+rerank trung bình 3 seed (có SD, ghi nhãn rõ), bỏ năm của các hàng Đề xuất, RORPCap116M từ Bảng2 bài gốc, số chưa báo cáo ghi –. Bảng2 bỏ cột Baseline43 chưa có và kiểm định tương ứng; Bảng6 bỏ hai dòng Baseline/M2 chưa đủ3seed; ghi tình trạng trong giới hạn. Bảng4 zero-text coverage ghi –.

593 ảnh CE42 D→DCO tăngCHAIRs3.88→4.22,4407 giảm3.97→3.20; nêu đúng, không quy nguyên nhân riêng C vì chưa có CE42 DC theo nhóm; CE43 DC tăng lỗi nhưng DCO có thể bù.

Chi phí dùng thời gian khấu hao theo thông lượng haiGPU = maxworker/5000 (39.56ms/ảnh decode), không gọi latency1ảnh. FLOPs cần user-run; không chạy Torch/model local theo AGENTS. Chuẩn bị probe không train nếu cần, để – tới khi đo, bỏ cột chi phí hoàn toàn trống khác. Kiểm tra cấu trúc/số liệu/PDF/nguồn; giữ bố cục và chất lượng hình.
