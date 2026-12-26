# Baseline CE43 run1 — ZIP của lượt guard lỗi cũ

User cung cấp `baseline_ce_seed43_test5000_rerank_run1_review.zip`, SHA256 `144ed2417f42709ef81753a225d77d1803362c4ecd537de636f96418e0f947c3`, 147 files. ZIP đọc1lần, cache `.git/baseline_ce43_rr_review_cache.json`.

`run_status.complete=false`, có failure.txt, không có root result/top1/worker/rerank result. Không có kết quả TEST/RR để tổng hợp. Các result.json nằm dưới input_source là kết quả nguồn TRAIN/VALID cũ, không phải TEST của lượt này.

Full source/runtime hashes khớp bản notebook43 gốc, không có helper V2. Binding đúng CE43v3/best8/SHA1014204e…. CUDA metadata2GPUs/NCCL PASS; trainingTorch2.11.0+cu130, inferenceTorch2.11.0+cu128. Guard cũ từ TEST199 từ chối trainingcu130 tại checkpoint_preflight. Không phải lỗi quyền tải ở lượt này; chưa chạy beam inference/scorer/rerank.

Policy metadata của V2 nhận đúng cặp thực tế trên (kiểm stdlib, không model/Torch/scorer local). Dùng `BASELINE_CE_SEED43_TEST5000_RERANK_RUNTIME_V2_2GPU.ipynb`; giữ nguồn best8, recipe và cả2GPUbeamchecks. Không càiTorch/retrain. ZIP cần gửi sau lượt mới: `baseline_ce_seed43_test5000_rerank_runtime_v2_run1_review.zip`. Nếu còn whole input_source trong phiên, V2 tự reuse; nếu phiên đã mất, dùng exactAPIv3 hoặc gắn fullOutputCE. Chưa có Baseline43 TEST/RR; chưa SD Baseline3seed.
