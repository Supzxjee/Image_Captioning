# Dàn ý bài báo: chú thích ảnh giảm ảo giác đối tượng

Dec 9, 2026 · @Duc Anh LE

Tổng khoảng 13–14 trang, bám layout của thầy. Mỗi công trình trong Bảng 1 phải được nhắc ở Mục I và phân tích ở Mục II.

| Mục | Trang | Viết gì | Bảng / Hình |
| --- | --: | --- | --- |
| Tóm tắt, từ khóa | 0,3 | Bốn ý: tại sao, làm thế nào, kết quả, tìm thấy gì | – |
| I. Giới thiệu | 1,5 | Vấn đề ảo giác đối tượng; các hướng hiện có và chỗ còn thiếu; kỹ thuật chính (ràng buộc vùng + rerank); 3 đóng góp dạng gạch đầu dòng; bố cục bài | – |
| II. Công trình liên quan | 1,5 | 2.1 Captioning dựa trên Transformer và CLIP; 2.2 Prompt và truy xuất (SmallCap, ViPCap, RORPCap, RACap, OSIC, VRST); 2.3 Ảo giác (Rohrbach, Biten, Dai, Petryk, MOCHa). Mỗi nhóm kết bằng điểm khác của bài | – |
| III. Phương pháp đề xuất | 3 | Pipeline; M1, M2, M3; giải mã và rerank; huấn luyện CE + SCST (đã có trong bản thảo) | Hình 1 pipeline; Hình 2 M3; Thuật toán 1 huấn luyện; Thuật toán 2 suy luận |
| IV.1–3. Dữ liệu, cài đặt, độ đo | 1 | Bộ chia Karpathy, tập CHECK, trùng lặp YOLO và tập sạch 593 ảnh; siêu tham số, phần cứng, quy tắc chọn checkpoint; các độ đo, CHAIR, độ bao phủ, McNemar | – |
| IV.4.1. Kết quả định lượng | 2 | So sánh với công trình gần đây; so sánh trong cùng hệ thống; kiểm tra trên tập sạch | Bảng 1 so sánh công trình; Bảng 2 Baseline vs Đề xuất sau SCST + McNemar; Bảng 3 tập sạch / tập trùng lặp |
| IV.4.2. Kết quả định tính | 1 | Ví dụ cải thiện và thất bại | Hình 3 (M3), Hình 4 (rerank) |
| IV.5. Ablation | 1,5 | Vai trò M2, M3, prompt; ba tín hiệu rerank; độ ổn định qua seed | Bảng 4 thành phần + độ bao phủ; Bảng 5 bảy tổ hợp rerank; Bảng 6 trung bình 3 seed |
| IV.6. Chi phí tính toán | 0,5 | Tham số, FLOPs, thời gian huấn luyện và suy luận | Bảng 7 |
| V. Kết luận | 0,5 | Tóm tắt kết quả, giới hạn, hướng phát triển | – |
| VI. Tài liệu tham khảo | 1 | Khoảng 25–30 mục | – |

**Bảng 1** gồm: SmallCap, ViPCap, [RORPCap](https://arxiv.org/html/2508.07318v1), [RACap](https://arxiv.org/html/2509.15883v1), OSIC, VRST và Đề xuất, tách hai nhóm sau CE và sau SCST. Cột: năm, tham số học, BLEU‑4, METEOR, CIDEr, SPICE, CHAIRs.
