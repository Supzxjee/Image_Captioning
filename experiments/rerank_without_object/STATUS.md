# D+C trên CE và SCST — 07/12/2026

**COMPLETE v225; CE DC đã được chấm CPU, SCST reuse v223.** [Kết quả đầy đủ](RESULT_V225.md), [audit](RESULT_V225.json). CE DC tăng CIDEr nhưng tăng CHAIRs; SCST DC giảm CHAIRs. Giữ nguyên kết quả trái giả thuyết, không tune theo TEST. Nội dung chuẩn bị bên dưới được giữ làm lịch sử, không thay thế kết quả cuối.

| Cấu hình Full B16 seed43 | CIDEr D | CIDEr DC | CHAIRs D | CHAIRs DC |
|---|---:|---:|---:|---:|
| CE v179, ứng viên v183 | 121,9843 | 124,4583 | 4,06% | 4,58% |
| SCST epoch2 v202, đánh giá v223 | 132,5474 | 132,5074 | 5,42% | 4,94% |

SCST D→DC giảm ròng 24/5.000 caption có cờ CHAIR: sửa 75, phát sinh 51; CHAIRs giảm 0,48 điểm phần trăm. CIDEr giảm 0,0400 điểm, không phải cải thiện mọi thang đo. Đây là kết quả đã audit từ v223, không tính mới trong lượt này; chưa có kết luận ý nghĩa thống kê. DCO vẫn tốt hơn DC về CHAIR ở lượt đó, nhưng lợi ích lựa chọn câu không chỉ xuất hiện khi có O.

Để giữ lineage, chọn CE seed43 best epoch8 v179 — nguồn khởi đầu của SCST v202 — thay vì lấy CE seed42 của bảng chính. Mỗi checkpoint so D/DC trong chính tập ứng viên của nó; không coi CE và SCST có cùng câu ứng viên. Giữ tỷ lệ D:C=3:4, min–max từng ảnh, constant→all1, tie beam sớm, không tuning theo TEST.

Notebook chấm mới tám thang đo cho CE DC; replay CE D basic/CHAIR, tái dùng CE D METEOR/SPICE sau kiểm caption/source/evaluator. Ghi riêng SCST v223 dưới khóa `SCST_reused`; cuối lượt xuất `comparison_ce_scst_x100.csv`, kết quả JSON, caption, metric phases, CHAIR counts/repairs/new flags, recall và độ dài.

**Chỉ rerank không dùng detector.** M3 khi sinh các ứng viên Full vẫn dùng vùng từ detector. Kết quả không chứng minh toàn hệ thống detector-free, không loại bỏ ảnh hưởng giao ảnh tiền huấn luyện và không thay thế đối chứng kiến trúc M3. References chỉ dùng chấm, không tham gia selector; snapshot selector không chứa detection/ROI/O.

Host kiểm 45 text members ZIP CE đúng SHA, worker/beam/CLIP/reference/nguồn lịch sử, 5.000 ID × 5 beam, exact top1 replay; bảy unit tests và bảy completion mocks PASS. Không chạy mô hình, CLIP, YOLO, Torch, scorer, Java hoặc Kaggle. Notebook chưa có điểm CE DC thực tế; người dùng chạy CPU/Internet ON, không Input/Secret/GPU. Không sửa bản thảo.

## Notebook đã bàn giao

`CE179_DC_RERANK_WITH_SCST223_COMPARISON_CPU.ipynb` tại Downloads: 36.940 byte, dưới giới hạn 1MB cả file và kernel source. Snapshot tải từ commit cố định `e6bc9b588b8590fa9d142767b89729ff4440d542`, public GET và SHA đã kiểm. Bảy unit tests, bảy completion mocks (gồm sáu từ chối output thiếu/sai), sáu download mocks và AST/source closure PASS. Xem `AUTHOR_CHECKS.json`, `BUILD_MANIFEST.json`, `DELIVERY.json`. Người dùng import notebook, CPU/Internet ON, không thêm Input/Secret; gửi `ce179_dc_with_scst223_cpu_review.zip` sau chạy. Chưa chạy scorer hoặc Kaggle.
