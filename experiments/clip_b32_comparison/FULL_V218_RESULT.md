# Full B/32 — CE10 và VALID5000, v218

Người dùng xác nhận **ducanh3/notebook7bc83c4c76/v218** ngày 02/12/2026. Full đã hoàn tất 10 epoch CE, seed42, 177.110 update và 5.667.470 caption events trên 113.287 ảnh TRAIN. Chọn **best.bin epoch9** theo CIDEr trên VALID; không SCST, rerank hoặc sử dụng TEST trong lượt này.

## So sánh đúng cặp

Baseline B/32 là `ducanh2403/2-vi-cai-kia-qua-nhieu/v261`, best10. Bảng này dùng **cùng VALID5000**, không dùng điểm TEST113,6161 của baseline để so với VALID của Full. Hai checkpoint đều chọn bằng maxVALID CIDEr trong cùng lịch10epoch.

| Thang đo | Baseline B/32 | Full B/32 | Full − baseline |
|---|---:|---:|---:|
| BLEU-1 | 76.4634 | 75.8297 | -0.6337 |
| BLEU-4 | 36.4567 | 35.4128 | -1.0440 |
| ROUGE-L | 56.6359 | 56.4445 | -0.1915 |
| CIDEr | 112.9135 | 113.2813 | +0.3678 |
| CHAIRs (%) | 8.9000 | 4.5000 | -4.4000 |
| CHAIRi (%) | 6.3224 | 3.1134 | -3.2090 |
| Recall đối tượng (%) | 41.5369 | 43.2823 | +1.7454 |

Điểm caption nhân100; chênh lệch các tỷ lệ theo điểm phần trăm. METEOR/SPICE chưa đo trong lượt CE này. NLL: 2,278929 → 2,436391; không dùng loss để thay quy tắc chọn checkpoint đã chốt. Baseline29.553.424 và Full53.183.736 tham số học được.

## Phân tích

CIDEr tăng **0,3678 điểm**: mức tăng nhỏ, chưa có bằng chứng về ý nghĩa thống kê. BLEU-1 giảm0,6337, BLEU-4 giảm1,0440, ROUGE-L giảm0,1915; không mô tả Full tốt hơn trên tất cả thang đo.

Tín hiệu rõ hơn là ảo giác đối tượng: CHAIRs giảm **4,40 điểm phần trăm**, tương đối49,44%; CHAIRi giảm3,2090 điểm phần trăm, tương đối50,76%. Số caption bị CHAIR đánh dấu giảm **445 → 225**; số lượt nhắc sai giảm **464 → 235**. Đồng thời Recall đối tượng tăng **41,5369% → 43,2823%**, số đối tượng đúng được nhắc theo phép đếm recall tăng6.616→6.894, tổng lượt nhắc đối tượng tăng7.339→7.548. Vì vậy, số liệu không chỉ là mô hình nhắc ít đối tượng hơn.

Caption Full ngắn hơn trung bình9,0910→8,4948 từ (−6,56%); 43caption dài≤2từ so với0 ở baseline. Cần giữ thông tin này khi diễn giải giảm ảo giác; chưa kiểm tra thủ công từng lỗi. CHAIR chỉ bao phủ đối tượng, không xác nhận đúng thuộc tính/hành động/quan hệ.

CIDEr Full tăng từ64,92 ởepoch1 lên113,28 ởepoch9, rồi giảm111,10 ởepoch10 trong khi TRAIN NLL vẫn giảm. Đây là dao động/khoảng cách TRAIN–VALID quan sát được, chưa xác định nguyên nhân. **Giữ best9**, không đổi sang checkpoint cuối vì đã train đủ10epoch. So cùngepoch9, baseline112,7927 soFull113,2813; không dùng đối chiếu phụ này thay bảng chọn best đã chốt.

Baseline↔Full là bằng chứng về **bổ sung chung M2+M3**, kèm tăng tham số. Chưa tách hiệu quả riêng M3 hoặc embedding chữ từ cặp này. Một seed/VALID đã dùng phát triển; chưa kết luận độ ổn định hoặc kết quả TEST của Full.

## Kiểm tra đã thực hiện

- 142 file được cache text,47source SHA khớp notebook FullV3 đã giao. .jsonl được bổ sung bằng một lần mở lại ZIP có kiểm SHA, sau đó chỉ đọc cache.
- 10history/50.000caption rows/1.780 dòng training log, 177.110update/5.667.470events, CIDEr theo ảnh và NLL theo số token khớp.
- CHAIR10.000caption tại best9 và cuối10 khớp caption sinh ra, input, counts và aggregate; không chạy lại scorer.
- HaiGPU/DDP preflight/causal/gradientfirst32+tail27/beam-path PASS theo artifact. Fresh initialization, common77tensor hash khớp baseline. Cùng snapshot visual, splitID, vocab, sequences, references, software, LR, lịch update và số captionevents; Full dùng đúng cache textB16/bank130/prompt175, ROI lưới7×7.
- Chỉ kiểm text/metadata/tính tổng local. Không Torch/autograd/model/scorer hoặc đọc binary trọng số local. Cache H5 thiếumodel_id, danh tínhB32 theo người dùng khai báo và fingerprint; revision/preprocessing extractor thực chưa xác minh độc lập.

Worker train+VALID **26.963,66giây (~7giờ29phút24giây)**; baseline12.228,34giây. Không gồm toàn bộ setup/finalquality hoặc billing; hai lượt không phải benchmark tốc độ được kiểm soát. Chuẩn bị metadata16,48giây, semantic52,79giây.

## Giữ output và đề nghị tiếp theo

Giữ toàn Output218: **best.bin epoch9 SHA `3bbbe767fb820b43de09027fe73387fbad933f724b39abc10c1638fe841f5865`**; checkpoint cuối SHA `696d7d913a1c20ae7778e37b49312a5440f1a334874d5f613ea3d5a7cfa5baaf`. Không đánh đồng best với checkpoint cuối.

Đề nghị tiếp theo: chấm **TEST5000 best9 v218**, giữ beam5/max20/top1/scorers như baselineB32; chưa tự chuẩn bị/chạy notebook, không thêm SCST/rerank hoặc đổi kiến trúc sau review này. Dùng TEST để kiểm tra mức giảm ảo giác và CIDEr có được giữ trên tập khác. Không sửa bài báo trong lượt này.

Chi tiết: [audit/result](FULL_V218_RESULT.json), [manifest](FULL_RUN1_ZIP_MANIFEST.json), [script](audit_full_v218.py), [protocol](PROTOCOL.md).
