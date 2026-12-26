# Baseline CE43 và44, TEST với và không xếp hạng lại

Seed43 đã có CE10 v3, không train lại. Chạy BASELINE_CE_SEED43_TEST5000_RERANK_2GPU.ipynb, nguồn ducanh2403/baseline-ce-seed43-fresh-ce10/3 đã điền sẵn. Bật Secret có quyền đọc nguồn.

Seed44 chưa train. Chạy BASELINE_CE_SEED44_FULL10_2GPU.ipynb với T4x2, Internet, hai Dataset ducanh2403/visual-cache và vuthetam/mscoco-2014. Không cần Secret. Giữ cấu hình CE10/FP32/global32/parallel3/dropout0.2 như42/43. Cap20h chỉ là giới hạn mã, thời lượng phiên do Kaggle cấp. Giữ toàn bộ Output và gửi review cùng SaveVersion.

Sau khi CE44 hoàn tất, chạy BASELINE_CE_SEED44_TEST5000_RERANK_2GPU.ipynb, điền SOURCE_VERSION='owner/notebook/version_CE44'. Bật Secret có quyền đọc nguồn. Hoặc mount toàn bộ Output CE44 và điền CHECKPOINT_ROOT. Binding kiểm đủ10epoch và tự xác định best theo maxVALID CIDEr. Không đoán bestepoch hay dùng checkpoint SCST.

Cả hai notebook chấm cần T4x2/Internet và ba Dataset visual-cache, mscoco-2014 có JPEG, objectdetectionecache. Không cần bank/prompt/UPT. Mỗi lượt xuất Baseline top1 và Baseline+rerank cùng D/C/O=.3/.4/.3, CLIP/detector/normalization nhưM2. Lưu top1 riêng, chặn chênh lệch top1 khi chấm lại. Không tuning trên TEST. Giữ toàn bộ Output để phục hồi CPU nếu bộ chấm lỗi.

Chỉ sau khi các lượt chạy thực tế hoàn tất mới có số liệu Baseline43/44 và SD ba seed. Agent đã kiểm tra tĩnh/metadata, chưa chạy mô hình/GPU/scorer.

`source_receipt.json` ghi hash payload ban đầu. `runtime_source_receipt.json` ghi hash thực tế sau khi tạo `CE_BINDING.json` và thay `REPLAY_RECEIPTS.json`; bản bảo tồn tại `Output/source` phải khớp. Khi gửi review, giữ cả hai receipt này.

NLL của captioner lưu ở `captioner_NLL` và `metrics.decoder_rank0.NLL`; không coi đây là NLL của câu sau rerank. Các kết quả TEST/rerank của CE43 và CE44 vẫn đang chờ người dùng chạy.
