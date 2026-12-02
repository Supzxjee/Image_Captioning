# Baseline B/32 — kết quả TEST5000

Hoàn tất ngày 02/12/2026. Checkpoint **ducanh2403/2-vi-cai-kia-qua-nhieu/v261**, best epoch 10, được chọn bằng CIDEr trên VALID trước TEST. Người dùng xác nhận output chấm **cùng notebook, v262**. SHA checkpoint `18822f358b54b7807416edc245d9f4fffbcdfb47696bc3da4d7493662d1554be`.

## Kết quả

| Thang đo | Baseline B/32 |
|---|---:|
| BLEU-1 | 76.0027 |
| BLEU-4 | 36.0019 |
| METEOR | 27.4279 |
| ROUGE-L | 56.4331 |
| CIDEr | 113.6161 |
| SPICE | 20.3973 |
| CHAIRs (%) | 9.2000 |
| CHAIRi (%) | 6.5448 |

Các điểm chất lượng caption đã nhân 100; CHAIRs/i trình bày theo %. Recall đối tượng 42,4044%; NLL 2,296608. Beam search K=5, tối đa 20 token mới, lấy câu đứng đầu theo log-probability tích lũy; không rerank, SCST hoặc huấn luyện trong lượt TEST này.

CHAIR ghi nhận **460/5.000 caption** chứa ít nhất một đối tượng ảo giác, **487/7.441 lượt nhắc đối tượng** bị đánh dấu. CHAIR đánh giá đối tượng, không xác nhận đúng/sai thuộc tính, hành động hoặc quan hệ.

## Ý nghĩa với câu hỏi nghiên cứu

Baseline B/32 đã có mốc TEST hoàn chỉnh để so với Full B/32 dùng cùng nguồn visual, decoder, lịch huấn luyện, tập ảnh và cách giải mã/chấm. Hiện chưa nhận kết quả Full B/32, vì vậy chưa có mức tăng để kết luận hiệu quả của phần ngữ nghĩa trên B/32.

Baseline ↔ Full đánh giá phần bổ sung M2+M3 chung. Để quy riêng mức tăng cho M3, cần đối chiếu M2-only ↔ Full trên cùng cấu hình; không diễn giải chênh lệch baseline ↔ Full thành hiệu quả riêng của M3.

Đối chiếu tham khảo với baseline B/16 cùng decoder: CIDEr 119,9613 → 113,6161 (−6,3453 điểm), CHAIRs 5,22% → 9,20% (+3,98 điểm phần trăm), CHAIRi 3,6854% → 6,5448% (+2,8594 điểm phần trăm). Hai cache có producer khác nhau; đây không phải phép thử chỉ thay patch size. Kết quả B/16 không thay thế đối chứng B/32 khi đánh giá Full B/32.

## Kiểm tra artifact

- ZIP gồm 74 file text đã cache; xác minh SHA toàn bộ cache và 33 payload nguồn với manifest notebook đã giao.
- Đúng 5.000 ID Karpathy TEST, hai rank 2.500 ảnh không trùng; 25.000 candidate có token/chuỗi/điểm beam khớp, top1 đúng candidate đầu. Vocab, references, PTB references và cấu hình decode khớp baseline B/16 đã audit.
- Hash caption, beam, scoring lock và input của bốn phase chấm khớp. Trung bình CIDEr/SPICE, NLL theo số token và các số đếm CHAIR tái tổng hợp đúng. METEOR dùng điểm corpus đã lưu, không lấy trung bình điểm ảnh để thay thế.
- Digest evaluator, Java và CoreNLP khớp B/16. Runtime báo cùng Torch CUDA 2.11.0+cu128, hai worker hoàn tất và GPU beam-path check PASS.
- Receipt TEST H5: 5.000×50×768 FP16, bỏ CLS còn 49 patch. Không đọc feature TRAIN/VALID trong lượt TEST. Header thiếu model_id: danh tính encoder B/32 theo Dataset người dùng khai báo, chưa được xác minh độc lập.

Chỉ kiểm tra text/metadata và tính tổng số liệu đã lưu; không chạy lại Torch, mô hình hoặc scorer. Review ZIP không chứa trọng số, H5 hoặc stage arrays; SHA các binary là runtime receipt, không phải kiểm tra lại byte local. Một seed và TEST đã từng tham gia các vòng phát triển của dự án; không tuyên bố tập kiểm tra hoàn toàn chưa từng được xem hoặc ý nghĩa thống kê.

Thời gian receipt: stage TEST 19,85 giây; worker lâu nhất 71,29 giây cho decode và teacher-forced NLL. Không bao gồm toàn bộ setup/chấm CPU và không phải quota tính phí.

## Lưu và tiếp tục

Giữ toàn bộ Output **v261** (best.bin) và **v262** (caption, beam, references, scoring inputs và điểm). Chờ kết quả Full B/32 đang chạy để so sánh đúng cặp. Không tự chạy thêm thí nghiệm hoặc sửa bài báo sau lượt review này.

Nguồn chi tiết: [RESULT.json](RESULT.json), [ZIP_MANIFEST.json](ZIP_MANIFEST.json), [audit_result.py](audit_result.py), [protocol đã chốt](PROTOCOL.md).
