# Baseline và M1+M2 sau CE — ba seed42/43/44, TEST top1 và rerank

Đủ3seed cho cả bốn cấu hình. Các điểm chất lượng nhân100; CHAIR/recall theo %. Mean và sampleSD(ddof1,n3) tính từ giá trị chưa làm tròn. Không chạy lại mô hình/scorer/Kaggle local.

| Độ đo | Baseline | Baseline + rerank | M1+M2 | M1+M2 + rerank |
|---|---:|---:|---:|---:|
| BLEU-1 | 77.61 ± 0.22 | 78.15 ± 0.11 | 77.77 ± 0.23 | 78.16 ± 0.20 |
| BLEU-4 | 37.43 ± 0.44 | 37.38 ± 0.25 | 38.05 ± 0.11 | 37.52 ± 0.22 |
| METEOR | 28.31 ± 0.15 | 28.94 ± 0.15 | 28.76 ± 0.11 | 29.29 ± 0.14 |
| ROUGE-L | 57.75 ± 0.19 | 58.06 ± 0.12 | 58.02 ± 0.07 | 58.29 ± 0.11 |
| CIDEr | 119.52 ± 0.89 | 122.77 ± 0.61 | 121.64 ± 0.24 | 123.82 ± 0.55 |
| SPICE | 21.37 ± 0.04 | 22.27 ± 0.10 | 21.81 ± 0.09 | 22.63 ± 0.14 |
| CHAIRs (%) | 5.71 ± 0.43 | 4.59 ± 0.14 | 4.86 ± 0.16 | 3.95 ± 0.21 |
| CHAIRi (%) | 4.01 ± 0.29 | 3.14 ± 0.10 | 3.41 ± 0.11 | 2.68 ± 0.12 |
| Object recall (%) | 43.11 ± 0.12 | 44.63 ± 0.23 | 43.70 ± 0.22 | 44.98 ± 0.17 |

| Seed | Baseline CIDEr | CHAIRs% | Baseline+RR CIDEr | CHAIRs% |
|---|---:|---:|---:|---:|
| 42 | 119.9613 | 5.22 | 122.9796 | 4.46 |
| 43 | 120.1079 | 5.88 | 123.2461 | 4.74 |
| 44 | 118.4946 | 6.02 | 122.0770 | 4.56 |

## Kết luận trong phạm vi bằng chứng

Rerank tăng CIDEr, giảm CHAIRs/CHAIRi và tăng recall ở cả ba seed của cả hai mô hình. Baseline BLEU-4 giảm ở42/43 nhưng tăng ở44; M1+M2 BLEU-4 giảm cả3seed. Không nói rerank cải thiện mọi độ đo.

- M1+M2 - Baseline, top1: mean ΔCIDEr +2.1152, ΔCHAIRs -0.8467 điểm phần trăm; CIDEr cao hơn/CHAIRs thấp hơn ở từng seed. Đây là thống kê mô tả, không tự suy ra ý nghĩa thống kê.
- M1+M2 - Baseline, rerank: mean ΔCIDEr +1.0534, ΔCHAIRs -0.6400 điểm phần trăm; CIDEr cao hơn/CHAIRs thấp hơn ở từng seed. Đây là thống kê mô tả, không tự suy ra ý nghĩa thống kê.

Tách lợi ích kiến trúc khỏi lợi ích rerank bằng matched-seed/matched-policy. Không quy toàn bộ gain từ Baseline top1 tới M1+M2+rerank cho kiến trúc.

## Nguồn và giới hạn

- Source JSON và SHA từng lượt nằm trong RESULT.json; Baseline43 TEST user xác nhận ducanh2403/2-vi-cai-kia-qua-nhieu/v292, CE43 nguồn v3/best8. Baseline44 outputv260/best7. Baseline42 outputv281/CEv188best9.
- Đã đối chiếu references/vocab/scorer digests/Java archives/CLIP assets/image SHA/detector rows/GT objects/beam/selector giữa6lượt. M2 mean/SD khớp nguyên bảng đã audit trước. Binary weights không được load/hash trên host.
- SD giữa3seed không phải CI theoảnh. Không gộp thành15.000ảnh độc lập, không claim significance/equivalence hoặc novelty từ bảng này. TEST lịch sử đã tiếp xúc trong phát triển.
- CE43: trainingcu130/inferencecu128 của cùng publicTorch2.11.0; user-run strictweights/GPUbeamchecks PASS, bitwise equivalence chưa xác lập. CE44: chưa có ZIP train đầy đủ để audit độc lập latest/log/binary, chỉ CE10 binding+TEST.
- NLL lịch sử thuộc captioner, không phải NLL của câu rerank; không đưa vào bảng9metrics. Giới hạn CHAIR/detector-overlap giữ nguyên. Không sửa manuscript hoặc trộn M3/SCST vào bảng CE này.
