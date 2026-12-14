# M2-only v232 → SCST 2 epoch + TEST/rerank

Dùng notebook `M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_RERANK_2GPU.ipynb` trong Downloads thay bản không rerank. GPU T4 x2, Internet ON, bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc nguồn `ducanh3/notebook7bc83c4c76/232`.

Gắn **4 Dataset**:
- `ducanh3/csa-scst-full-karpathy-cache-v1`
- `ducanh2403/visual-cache`
- `vuthetam/mscoco-2014`: cần `dataset_coco.json` và JPEG TEST.
- `ducanh2403/objectdetectionecache`: file `objectdetectioncache.json`.

Đường dẫn nằm đầu cell cấu hình. Không cần prompt-test-cache hoặc cache M3. CE best epoch8 và SHA đã khóa; không cần gắn output v232 vì tải bằng API đúng version.

Huấn luyện giữ nguyên bản M2-only đã giao và recipe baseline seed43: hai epoch, 7.082 update, global batch32, FP32, beam5, reward CIDEr-D, Adam4e-6. VALID chấm top1 sau epoch1/2. TEST dùng endpoint epoch2 cố định, sinh năm beam một lần rồi chấm top1 và rerank D/C/O=0,3/0,4/0,3. Không quét trọng số.

`WALL_HOURS=10` là giới hạn dừng toàn lượt, không phải dự báo thời gian. Dự phòng chấm điểm vẫn7200giây; rerank dùng thêm thời gian trong phần này. Nếu thiếu giờ, giữ Output để recovery, không train lại. Training source hashes không đổi, nên resume nguyên Adam/RNG/cursor như bản không rerank; `RESUME_ROOT` là toàn bộ output SCST trước đó, `RUN_TAG` mới.

Output mặc định `/kaggle/working/m2_only_v232_seed43_beam_scst2_rerank_run1`:
- `epoch1/`, `epoch2/`, `checkpoint.bin`: giữ toàn bộ trọng số và receipts.
- `VALID_epoch1/`, `VALID_epoch2/`: top1.
- `TEST_epoch2/result.json`: top1, giữ nguyên độc lập.
- `TEST_epoch2/rerank/result.json`: trước/sau rerank, BLEU1/4, METEOR, ROUGE-L, CIDEr, SPICE, CHAIRs/i, Recall; NLL lấy cùng captioner, không phải NLL của selector.
- `TEST_epoch2/rerank/candidate_scores.json`: D/C/O và điểm tổng cho từng ứng viên; `selected_ranks.json`, CLIP scores, SHA nguồnbeam phục vụ kiểm tra/recovery.

Gửi `m2_only_v232_seed43_beam_scst2_rerank_run1_review.zip`; review không chứa weights, giữ cả thư mục Output. Nếu scorer lỗi, checkpoint và caption vẫn giữ; `result.json` cấp gốc phân biệt top1 đã hoàn tất với rerank hoàn tất.

Kiểm tra local: 6 test gốc +4 test rerank PASS; syntax, SHA, training payload byte-identical, receipt từ hai rank, sai endpoint bị chặn, normalization/tie/fixed weights. Notebook363850bytes (<1MB). Chưa chạy CUDA/model/API/scorer; người dùng tự chạy Kaggle.
