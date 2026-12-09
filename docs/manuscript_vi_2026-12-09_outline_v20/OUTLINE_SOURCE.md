# Dàn ý bài báo: chú thích ảnh giảm ảo giác đối tượng

Dec 9, 2026 · @Duc Anh LE

Khoảng 14 trang, bám layout của thầy, toàn bộ thực nghiệm trên CLIP ViT‑B/16. Bỏ phần phân tích nhóm ảnh theo detector, chỉ giữ một câu ở 4.1 và một ý trong phần giới hạn. Mỗi công trình trong Bảng 1 phải được nhắc ở Mục I và phân tích ở Mục II.

| Mục | Trang | Viết gì | Bảng / Hình |
| --- | --: | --- | --- |
| Tóm tắt, từ khóa | 0,3 | Tại sao, làm thế nào, kết quả (CIDEr, CHAIRs, p), tìm thấy gì | – |
| I. Giới thiệu | 1,5 | Vấn đề ảo giác đối tượng; các hướng hiện có và chỗ còn thiếu; kỹ thuật chính (ràng buộc vùng + rerank); 3 đóng góp; bố cục bài | – |
| II. Công trình liên quan | 1,5 | 2.1 Transformer và CLIP (gồm baseline Transformer + CLIP của Barraco 2022, OSIC, VRST); 2.2 Prompt và truy xuất (SmallCap, ViPCap, RORPCap, RACap); 2.3 Ảo giác (Rohrbach, Biten, Dai, Petryk, MOCHa) | – |
| III. Phương pháp đề xuất | 2,8 | Pipeline; M1, M2, M3; giải mã và rerank; huấn luyện CE + SCST | Hình 1 pipeline; Hình 2 M3; Thuật toán 1 huấn luyện; Thuật toán 2 suy luận |
| IV.1. Dữ liệu | 0,3 | Bộ chia Karpathy; TUNE/CHECK từ VALID; một câu: YOLOv8m huấn luyện trên COCO train2017 | – |
| IV.2. Cài đặt | 0,5 | Siêu tham số, phần cứng, quy tắc chọn checkpoint theo VALID; định nghĩa mô hình cơ sở (bỏ M2, M3) và câu tái hiện: 119,96 CIDEr so với 119,9 công bố | – |
| IV.3. Độ đo | 0,4 | BLEU, METEOR, ROUGE‑L, CIDEr, SPICE; CHAIRs/i; độ bao phủ; McNemar và Holm | – |
| IV.4.1. Kết quả định lượng | 1,5 | So sánh với công trình công bố; rerank sau SCST | Bảng 1 so sánh công bố; Bảng 2 Đề xuất vs + rerank sau SCST, kèm b/c và p |
| IV.4.2. Kết quả định tính | 1 | Ví dụ cải thiện và thất bại | Hình 3 (M3); Hình 4 (rerank) |
| IV.5. Ablation | 2 | Vai trò M2, M3, nội dung prompt; ba tín hiệu rerank; kiểm tra trọng số; độ ổn định qua seed | Bảng 3 thành phần + độ bao phủ + p; Bảng 4 bảy tổ hợp rerank; Bảng 5 trọng số trên CHECK; Bảng 6 trung bình 3 seed |
| IV.6. Chi phí tính toán | 0,5 | Tham số, FLOPs, thời gian huấn luyện và suy luận | Bảng 7 |
| V. Kết luận | 0,7 | Tóm tắt kết quả; giới hạn (YOLO đã thấy ảnh TEST, ablation một seed, CHAIR chỉ 80 lớp, 2 epoch SCST); hướng phát triển | – |
| VI. Tài liệu tham khảo | 1 | Khoảng 30 mục | – |

**Bảng 1** gồm hai nhóm, sau CE và sau SCST. Các dòng: Transformer + CLIP ViT‑B/16 ([Barraco 2022](https://iris.unimore.it/bitstream/11380/1271225/2/2022_CVPRW_CLIP_Features.pdf): CE 37,2 / 28,4 / 57,5 / 119,9 / 21,3; SCST 38,7 / 29,2 / 58,8 / 132,7 / 23,0 cho BLEU‑4 / METEOR / ROUGE‑L / CIDEr / SPICE), SmallCap, ViPCap, [RORPCap](https://arxiv.org/html/2508.07318v1), [RACap](https://arxiv.org/html/2509.15883v1), OSIC, VRST, Đề xuất và Đề xuất + rerank (trung bình 3 seed ở nhóm CE). Cột: năm, tham số học, BLEU‑4, METEOR, CIDEr, SPICE, CHAIRs. Chú thích bảng ghi rerank dùng thêm CLIP và YOLO khi suy luận. Sau SCST, không khẳng định vượt baseline công bố (132,7).
