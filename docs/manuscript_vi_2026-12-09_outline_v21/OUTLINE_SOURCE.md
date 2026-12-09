# Dàn ý bài báo: chú thích ảnh giảm ảo giác đối tượng

Dec 9, 2026 · @Duc Anh LE

Khoảng 13 trang, bám layout của thầy, toàn bộ thực nghiệm trên CLIP ViT‑B/16. So sánh với công trình công bố chỉ ở giai đoạn CE; SCST dùng để phân tích xu hướng ảo giác trong cùng hệ thống. Mỗi công trình trong Bảng 1 phải được nhắc ở Mục I và phân tích ở Mục II.

| Mục | Trang | Viết gì | Bảng / Hình |
| --- | --: | --- | --- |
| Tóm tắt, từ khóa | 0,3 | Tại sao, làm thế nào, kết quả sau CE (CIDEr, CHAIRs, p), SCST làm tăng ảo giác và rerank kéo lại | – |
| I. Giới thiệu | 1,5 | Vấn đề ảo giác đối tượng; các hướng hiện có và chỗ còn thiếu; kỹ thuật chính (ràng buộc vùng + rerank); 3 đóng góp; bố cục bài | – |
| II. Công trình liên quan | 1,5 | 2.1 Transformer và CLIP (Barraco 2022, VRST); 2.2 Prompt và truy xuất (SmallCap, ViPCap nhắc ngắn; RORPCap, RACap phân tích kỹ); 2.3 Ảo giác (Rohrbach, Biten, Dai, Petryk, MOCHa) | – |
| III. Phương pháp đề xuất | 2,8 | Pipeline; M1, M2, M3; giải mã và rerank; huấn luyện CE + SCST | Hình 1; Hình 2; hai thuật toán làm gọn (gộp hoặc đặt hai cột), bỏ nếu thầy đồng ý |
| IV.1. Dữ liệu | 0,3 | Bộ chia Karpathy; TUNE/CHECK từ VALID; một câu: YOLOv8m huấn luyện trên COCO train2017 | – |
| IV.2. Cài đặt | 0,5 | Siêu tham số, phần cứng, chọn checkpoint theo VALID; định nghĩa mô hình cơ sở và câu tái hiện (119,96 so với 119,9); SCST 2 epoch để khảo sát xu hướng ảo giác | – |
| IV.3. Độ đo | 0,4 | BLEU, METEOR, ROUGE‑L, CIDEr, SPICE; CHAIRs/i; độ bao phủ; McNemar với Holm trên một họ năm kiểm định | – |
| IV.4.1. Kết quả định lượng | 1,3 | So sánh với công trình công bố sau CE; SCST làm tăng ảo giác và tác dụng của rerank | Bảng 1 so sánh công bố (CE); Bảng 2 Full sau CE, SCST1, SCST2 và + rerank, kèm b/c, p |
| IV.4.2. Kết quả định tính | 1 | Ví dụ cải thiện và thất bại | Hình 3 (M3); Hình 4 (rerank) |
| IV.5. Ablation | 2 | Vai trò M2, M3, nội dung prompt; ba tín hiệu rerank; kiểm tra trọng số; độ ổn định qua seed | Bảng 3 thành phần + độ bao phủ (thêm cho zero‑text) + p; Bảng 4 bảy tổ hợp rerank; Bảng 5 trọng số trên CHECK; Bảng 6 trung bình 3 seed |
| IV.6. Chi phí tính toán | 0,5 | Tham số, FLOPs (đo bằng fvcore, nếu không kịp thì bỏ cột), thời gian huấn luyện và suy luận | Bảng 7 |
| V. Kết luận | 0,7 | Tóm tắt kết quả; giới hạn (YOLO đã thấy ảnh TEST, TEST đã xem qua báo cáo tuần, ablation một seed, CHAIR chỉ 80 lớp, SCST 2 epoch); hướng phát triển | – |
| VI. Tài liệu tham khảo | 1 | Khoảng 30 mục | – |

**Bảng 1** chỉ giữ nhóm CE. Tiêu chí ghi trong câu dẫn: baseline cùng backbone và các phương pháp khai thác thông tin đối tượng–quan hệ công bố gần đây. Các dòng: Transformer + CLIP ViT‑B/16 ([Barraco 2022](https://iris.unimore.it/bitstream/11380/1271225/2/2022_CVPRW_CLIP_Features.pdf), 119,9), [RORPCap](https://arxiv.org/html/2508.07318v1) (120,5), [RACap](https://arxiv.org/html/2509.15883v1) (123,0), VRST (125,0), Đề xuất và Đề xuất + rerank (cả hai lấy trung bình 3 seed: 121,76 và 124,88). Cột: năm, tham số học, BLEU‑4, METEOR, CIDEr, SPICE, CHAIRs. Chú thích ghi rerank dùng thêm CLIP và YOLO khi suy luận.

**Họ kiểm định Holm** (năm phép, dùng chung toàn bài): Baseline–Full CE, M2–Full CE, DC–DCO CE, DC–DCO SCST, Full–rerank SCST. Thay mọi chỗ "Holm3" bằng "Holm"; p Baseline–Full sau hiệu chỉnh là 0,0002.
