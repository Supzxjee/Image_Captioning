# Baseline CE43 và44, TEST với và không xếp hạng lại

**Đã hoàn tất:** Baseline43 TEST/RR V2 nguồn `ducanh2403/2-vi-cai-kia-qua-nhieu/v292`; Baseline44 nguồn `ducanh3/notebook7bc83c4c76/v260`. Đã đủ Baseline42/43/44. Xem `../ce_three_seed_comparison/RESULT.md` cho bảng4cấu hình/3seed. Hướng dẫn chạy bên dưới giữ để truy xuất và phục hồi; không cần chạy lại các lượt đã audit.

Seed43 đã có CE10 v3, không train lại. Dùng bản mới `BASELINE_CE_SEED43_TEST5000_RERANK_RUNTIME_V2_2GPU.ipynb`; nguồn `ducanh2403/baseline-ce-seed43-fresh-ce10/3` đã điền sẵn. Bật Secret có quyền đọc nguồn, hoặc trỏ CHECKPOINT_ROOT tới whole completed CE output. Bản cũ bị guard kế thừa từ TEST199 chặn trainingTorchcu130 của đúng CE43; V2 sửa riêng policy của checkpoint đã audit, không cài Torch hoặc đổi mô hình/beam/rerank. V2 tự dùng lại thư mục input_source của lượt lỗi nếu còn trong cùng phiên và ghi Output mới `baseline_ce_seed43_test5000_rerank_runtime_v2_run1`. Nếu cần chạy ở phiên mới thì tải nguồn lại hoặc gắn toàn bộ output. Giữ strictweights/GPU beam checks; static/metadata/mock PASS không thay cho user-run CUDA.

Seed44 đã hoàn tất v260. Bản BASELINE_CE_SEED44_FULL10_2GPU.ipynb đã gộp **train CE10 → TEST top1 → rerank**. Chọn T4x2, Internet và gắn đủ ba Dataset ducanh2403/visual-cache, vuthetam/mscoco-2014 (JSON + JPEG), ducanh2403/objectdetectionecache từ đầu. Không cần Secret hoặc điền nguồn checkpoint. Run All sẽ dùng best theo VALID của lượt train vừa hoàn tất. Giữ CE10/FP32/global32/parallel3/dropout0.2 như42/43. Cap tổng20h chỉ là giới hạn mã; eval tối đa4h trong thời gian còn lại, thời lượng phiên do Kaggle cấp. Gửi baseline_ce_seed44_full10_test_rerank_review.zip kèm Save Version, giữ cả hai thư mục CE và TEST/rerank.

Notebook BASELINE_CE_SEED44_TEST5000_RERANK_2GPU.ipynb vẫn giữ để chấm riêng nếu CE44 đã hoàn tất nhưng phần eval trong phiên gộp không chạy xong. Điền SOURCE_VERSION='owner/notebook/version_CE44', bật Secret có quyền đọc nguồn; hoặc mount toàn bộ Output CE44 và điền CHECKPOINT_ROOT. Không train lại vì lỗi chấm. Binding kiểm đủ10epoch và tự xác định best theo maxVALID CIDEr. Không đoán bestepoch hay dùng checkpoint SCST.

Cả hai notebook chấm cần T4x2/Internet và ba Dataset visual-cache, mscoco-2014 có JPEG, objectdetectionecache. Không cần bank/prompt/UPT. Mỗi lượt xuất Baseline top1 và Baseline+rerank cùng D/C/O=.3/.4/.3, CLIP/detector/normalization nhưM2. Lưu top1 riêng, chặn chênh lệch top1 khi chấm lại. Không tuning trên TEST. Giữ toàn bộ Output để phục hồi CPU nếu bộ chấm lỗi.

Chỉ sau khi các lượt chạy thực tế hoàn tất mới có số liệu Baseline43/44 và SD ba seed. Agent đã kiểm tra tĩnh/metadata, chưa chạy mô hình/GPU/scorer.

`source_receipt.json` ghi hash payload ban đầu. `runtime_source_receipt.json` ghi hash thực tế sau khi tạo `CE_BINDING.json` và thay `REPLAY_RECEIPTS.json`; bản bảo tồn tại `Output/source` phải khớp. Khi gửi review, giữ cả hai receipt này.

NLL của captioner lưu ở `captioner_NLL` và `metrics.decoder_rank0.NLL`; không coi đây là NLL của câu sau rerank. Các kết quả TEST/rerank của CE43 và CE44 vẫn đang chờ người dùng chạy.
