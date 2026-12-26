# Baseline CE43 TEST5000 + rerank V2 — COMPLETE/AUDITED

User xác nhận output `ducanh2403/2-vi-cai-kia-qua-nhieu/v292`. Nguồn CE `ducanh2403/baseline-ce-seed43-fresh-ce10/3`, best8SHA `1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc`, max VALID CIDEr×100 118.398300.

| Độ đo | Baseline43 top1 | Baseline43 + rerank |
|---|---:|---:|
| BLEU-1 | 77.72 | 78.25 |
| BLEU-4 | 37.63 | 37.57 |
| METEOR | 28.34 | 29.06 |
| ROUGE-L | 57.79 | 58.12 |
| CIDEr | 120.11 | 123.25 |
| SPICE | 21.40 | 22.38 |
| CHAIRs (%) | 5.88 | 4.74 |
| CHAIRi (%) | 4.09 | 3.24 |
| Object recall (%) | 43.15 | 44.82 |

Rerank ΔCIDEr +3.1382, ΔCHAIRs -1.14 điểm phần trăm; BLEU4 giảm nhẹ -0.0533. 294→237câu bị cờ, 301→247hallucinatedmentions. Sửa102/tạo45câu bị cờ, McNemar exact hai phía p=2.938675814e-06, raw/chưa điều chỉnh đa kiểm định, phân tích bổ sung.

- 190225 metadata/arithmetic assertions PASS: source/runtime hashes khớp V2, đúng reviewed identity/CE10history/best8, runtimepreflight và cả2rank beam-path checks PASS; 5000IDs/25000scores/10000caps/token-text/normalization/CHAIRRecall/CIDErmeans/scorecompleteness.
- Training Torch2.11.0+cu130 → inference2.11.0+cu128, policy đúng reviewedSHA và bitwise equivalence chưa xác lập. Không cài lại Torch hoặc đổi weights/model/beam/selector/scorers. Source cũ và ZIP lỗi vẫn giữ riêng.
- Cùng references/vocab/evaluatorJava/CLIP/imageSHA/detector/GT/beam/selector với M2seed43. Cùngrerank M2 đạt C124.4423/CHs4.18%, hơnBaseline43 +1.1962CIDEr/−.56ppCHs. Không quy toàn bộ gain rerank cho kiến trúc.
- ZIP SHA256 `16c79e9beda9c24888e948fcadc614449569b7539ba3da25d0c3762aa53075be`,111files, đọc1lần/cache `.git/baseline_ce43_rr_v2_review_cache.json`. Không chạy Torch/model/scorer local và không độc lập load/hash binaryweight. FullCE43 metadata đã audit trước; không cần train lại.
- Đủ Baseline ba seed; bảng mean±sampleSD và đối chiếu4cấu hình tại `../../ce_three_seed_comparison/RESULT.md`. SDseed không phải CIảnh; TEST lịch sử đã tiếp xúc. Không sửa manuscript.
