# Baseline SCST seed 43: phục hồi v18 đã hoàn tất

Nguồn đánh giá: `ducanh2403/baseline-ce-seed43-fresh-ce10/18`; nguồn huấn luyện SCST v14; CE nguồn v3, best epoch 8. Checkpoint SCST epoch 2 giữ SHA `e9d321d6d8d14f30d6cfc86ea55437fd8761e195e9af03d6eb071cc26dae8ff2`. Không huấn luyện thêm trong phiên phục hồi. Đã chấm đủ VALID hai epoch và TEST5000 của epoch 2 cố định.

## TEST5000: cùng seed CE 43, seed SCST 4342 và hai epoch

| Thang đo | Baseline + SCST | Full + SCST | Full + SCST + rerank |
|---|---:|---:|---:|
| BLEU-1 | 80.38 | 81.44 | 82.06 |
| BLEU-4 | 39.18 | 40.36 | 40.04 |
| METEOR | 28.43 | 29.12 | 29.34 |
| ROUGE-L | 58.82 | 59.35 | 59.48 |
| CIDEr | 128.07 | 132.55 | 132.85 |
| SPICE | 22.23 | 23.06 | 23.55 |
| CHAIRs (%) | 7.20 | 5.42 | 4.04 |
| CHAIRi (%) | 4.65 | 3.56 | 2.69 |
| Recall đối tượng (%) | 46.89 | 47.26 | 47.33 |

Full trước rerank tăng 4,48 CIDEr, giảm CHAIRs 1,78 điểm phần trăm (360 xuống 271 câu bị gắn cờ; giảm tương đối 24,72%) và giảm CHAIRi 1,09 điểm phần trăm. Tám thước đo chính đều thuận lợi hơn. Số lần nhắc đối tượng gần tương đương: 7.965 ở Baseline và 7.954 ở Full; recall Full nhích từ 46,89% lên 47,26%. Vì vậy, kết quả không gợi ý việc giảm cờ chủ yếu bằng cách cắt bớt toàn bộ nội dung đối tượng.

Hàng Full + SCST trước rerank là đối chiếu chính với Baseline, vì cùng lấy câu đầu beam. Rerank là thành phần suy luận bổ sung: Full 132,55→132,85 CIDEr, CHAIRs 5,42→4,04%. So Baseline với hệ thống hoàn chỉnh, chênh lệch là +4,79 CIDEr và −3,16 điểm phần trăm CHAIRs, nhưng không quy toàn bộ chênh lệch này cho kiến trúc.

## VALID của Baseline

| Checkpoint | CIDEr | CHAIRs (%) | CHAIRi (%) | Recall (%) |
|---|---:|---:|---:|---:|
| VALID_epoch1 | 124.08 | 7.70 | 5.08 | 44.94 |
| VALID_epoch2 | 127.78 | 7.76 | 5.02 | 45.85 |

So cùng Baseline CE seed43 trên VALID: CIDEr 118,40→127,78, CHAIRs 6,34→7,76% sau hai epoch. Điều này phù hợp với quan sát trước đó: tối ưu CIDEr bằng SCST không đồng thời bảo đảm giảm ảo giác. Chưa có TEST CE Baseline seed43; không lấy TEST CE seed42 làm mốc để tính mức tăng SCST cho seed43.

## Kiểm tra và diễn giải

464 kiểm tra SHA/cache, nguồn đánh giá và huấn luyện, checkpoint, caption/beam, IDs/refs, phép gộp NLL, CHAIR, điểm CIDEr và SPICE lưu theo ảnh PASS. METEOR giữ điểm corpus từ bộ chấm; không lấy trung bình điểm từng câu thay cho corpus METEOR. Full dùng lại kết quả đã kiểm tra tại `ducanh3/notebook7bc83c4c76/v202`.

Hai mô hình cùng dữ liệu TRAIN, batch toàn cục 32, beam 5, giới hạn 20 token, baseline thưởng trung bình năm beam, pure SCST, Adam 4e-6, hai epoch/7.082 update, FP32 và seed. Full và Baseline khác triển khai, số tham số và bản CUDA của Torch (Full cu128, Baseline cu130); không tuyên bố quỹ đạo học giống nhau từng bit. So sánh hiện có một seed; không phải phép kiểm chứng riêng M3 hoặc đối chứng cân bằng dung lượng. Tập TEST đã được dùng trong các báo cáo trước.

Không chạy model/Torch/scorer/Kaggle local. Chưa chạy bootstrap hoặc McNemar cho cặp SCST mới và chưa sửa bản thảo. Có thể đưa kết quả đối chứng SCST cùng seed này vào bảng thực nghiệm khi cập nhật bài.
