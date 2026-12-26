# Baseline CE seed44 TEST5000 + rerank — COMPLETE/AUDITED

Người dùng xác nhận nguồn `ducanh3/notebook7bc83c4c76/v260`. ZIP chỉ chứa phần TEST/rerank; CE binding trỏ tới output train44 cùng phiên, có lịch VALID đủ10epoch và first max tại epoch7 (VALID CIDEr ×100 = 118.649694). Checkpoint SHA256: `e77379f1aae71e934d256ffb99bf354d73b5c336ef0df2c4bc77d07cf6c57d03`.

| Độ đo | Baseline44 top1 | Baseline44 + rerank | M1+M2 seed44 | M1+M2 seed44 + rerank |
|---|---:|---:|---:|---:|
| BLEU-1 | 77.35 | 78.03 | 77.96 | 78.24 |
| BLEU-4 | 36.92 | 37.10 | 38.18 | 37.68 |
| METEOR | 28.15 | 28.76 | 28.63 | 29.13 |
| ROUGE-L | 57.55 | 57.92 | 58.04 | 58.26 |
| CIDEr | 118.49 | 122.08 | 121.89 | 123.61 |
| SPICE | 21.32 | 22.17 | 21.73 | 22.47 |
| CHAIRs (%) | 6.02 | 4.56 | 5.02 | 3.90 |
| CHAIRi (%) | 4.24 | 3.12 | 3.52 | 2.63 |
| Object recall (%) | 43.19 | 44.67 | 43.78 | 44.97 |

Rerank tăng CIDEr 3.5824, giảm CHAIRs 1.46 điểm phần trăm và tăng recall 1.4797 điểm phần trăm. Cả9 độ đo đều tốt hơn ở seed44 (CHAIR thấp hơn là tốt). 301→228 câu bị cờ; 313→237 hallucinated mentions. Rerank sửa112/tạo39câu bị cờ; McNemar exact hai phía p=2.271450284e-09, chưa hiệu chỉnh đa kiểm định. Đây là phân tích bổ sung, không phải CI theo seed.

So cùng seed44 và cùng chế độ rerank, M1+M2 còn +1.5312 CIDEr và −0.66 điểm phần trăm CHAIRs. So top1 cùng seed: +3.3940 CIDEr và −1.00 điểm phần trăm CHAIRs. Không quy toàn bộ gain của rerank cho kiến trúc.

## Bằng chứng và giới hạn

- 190216 metadata/arithmetic assertions PASS: payload và runtime SHA, CE identity/history/best, top1 replay, 5.000 TEST IDs, 25.000 điểm ứng viên, CLIP score receipts, token→caption, D/C/O normalization, 10.000 caption, CHAIR/recall counts, CIDEr per-image means, METEOR/SPICE completeness. Chỉ tính lại số học từ artifact đã lưu; không chạy scorer/model/Torch/Java/Kaggle trên host.
- Cùng M1+M2 seed44: references/vocab/PTB references/evaluator digests/Java archives/CLIP assets/image SHA/detector inputs/GT objects/beam contracts/selector. NLL captioner = 2.2263060207637535; chưa phải NLL của câu rerank được chọn.
- ZIP đã đọc một lần; text+raw SHA cache tại `.git/baseline_ce44_rr_review_cache.json`, ZIP SHA256 `6bc4e6322404561d4e7c1e9a954fe121a286c8a9d1b6692861c43bcbd0ba4ddb`.
- Chưa nhận ZIP training hoặc review gộp: CE10 được đối chiếu qua CE_BINDING/history/source identity và runtime guards; chưa độc lập audit toàn bộ progress/latest/checkpoint binary hoặc các log TRAIN/VALID. Không cần chạy lại mô hình chỉ để bổ sung các artifact này.
- Baseline42 và44 hiện đã có TEST/rerank; Baseline43 còn thiếu. Chưa báo mean±SD Baseline ba seed. M2 đã đủ ba seed; không chạy lại các kết quả đã audit.
- CHAIR và tín hiệu detector có giới hạn đã ghi trong protocol; không coi detector là nhãn xác nhận ảo giác chắc chắn. TEST lịch sử đã tiếp xúc trong phát triển, một seed không đủ kết luận tổng quát.
