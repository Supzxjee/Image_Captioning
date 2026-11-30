# Baseline + SCST hai epoch

Mở `BASELINE_PARALLEL3_V188_BEAM_SCST_2EPOCH_VALID_TEST_2GPU.ipynb` trên Kaggle, chọn GPU T4×2, Internet ON và bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc `ducanh3/notebook7bc83c4c76/188`.

Gắn ba Dataset:

- `/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1`
- `/kaggle/input/datasets/vuthetam/mscoco-2014`
- `/kaggle/input/datasets/ducanh2403/visual-cache`

Để `CHECKPOINT_ROOT=''`: notebook tự tải đúng best.bin v188 qua API và kiểm SHA. Không cần gắn output của notebook khác. Nếu gắn file nguyên vẹn đúng SHA, có thể điền đường dẫn file tại `CHECKPOINT_ROOT`. Nếu đường dẫn Dataset khác, sửa `CACHE_ROOT`, `COCO_JSON`, `VISUAL_CACHE` ở cell cấu hình.

Save & Run All. Preflight kiểm hai GPU, beam/loss/gradient, ba shard và tail7 rồi bỏ6update thử. Sau đó baseline CE seed42 best9 học SCST hai epoch; giữ Adam/RNG qua epoch2. Lưu mỗi endpoint, latest atomic mỗi100update; cap10h wall gồm setup/eval, không phải ETA hay số giờ GPU được tính quota.

Cuối lượt có VALID cho cả hai endpoint và TEST đầy đủ8chỉ số cho endpoint2 cố định, cùng5beam/ảnh. Không rerank baseline. So với Full SCST2 trước rerank132.5474; Full+rerank132.8530 trình bày riêng. Baseline42 khác Full43, nên chưa tách seed khỏi cơ chế.

Nếu cap/lỗi: giữ **toàn bộ Output** và gửi reviewZIP. Không restart từ CE. Resume bằng nguyên output cũ ở `RESUME_ROOT`, run tag mới; notebook kiểm cùng nguồn/recipe/software/cache và khôi phục epoch/cursor/Adam/RNG. Nếu scorer lỗi sau train, giữ caption để chuẩn bị recovery CPU thay vì sinh lại. Không đổi source/recipe để tiếp một checkpoint đã lưu.

Đã kiểm tra7host tests: compile40payload/cells, source SHA/import closure, recipe/loss parity,7.084mốc resume của hai epoch, từ chối checkpoint ngoại lai, mock endpoint loader và rebind VALID/TEST. Chưa chạy API thật/CUDA/model/Java/scorers; static PASS không thay GPU PASS. Protocol ở `PROTOCOL.md`.
