# Visual B/32, baseline và Full — 02/12/2026

Người dùng chốt chỉ đổi nguồn visual sang CLIP ViT-B/32, giữ bank/prompt chữ B/16, và yêu cầu hai notebook đúng cấu hình huấn luyện cũ. Không tự chạy mô hình local hoặc Kaggle. Chuẩn bị hai notebook local tự chứa để người dùng chạy; không sửa kết quả/bản thảo.

## Câu hỏi và phạm vi

So sánh baseline thị giác với Full M1/M2/M3 trên cùng cache visual B/32. Đồng thời có thể đối chiếu với kết quả B/16 cũ, nhưng đây là thay nguồn visual, không thay cả mã hóa ảnh/chữ. Không bảo đảm điểm hoặc thời gian sẽ tốt hơn. Full giữ nguyên danh từ/động từ, embedding B/16, prompt, box, class+IoU và liên kết ROI. Chỉ tính lại fractional pooling/mặt nạ trên lưới7×7 thay14×14.

## Recipe phải giữ nguyên

- Fresh seed42, TRAIN113287/566747 caption events mỗi epoch, VALID5000/25010 caption events,10epoch CE, global32,17711update/epoch,177110update toàn lượt; sampler image-grouped42+epoch, không feature sharing.
- Decoder parallel3lớp,d512,8heads,FFN2048,dropout.2; projection768→512; Full giữ150prototypes và8object/3relation slots. Baseline cùng V vào hai cross-attention của cùng decoder, bỏ M2/M3; tổng tham số khác.
- Accelerate1.15.0/DDP2GPU, FP32, accum1, TF32off; Adam betas(.9,.99),eps1e-8,weight_decay0,clipping1; warmup1epoch8e-6→1e-4 rồi cosine về1e-5, đúng token-normalized CE và tail27=16+11. Giữ per-step reductions, per500 checkpoint, VALID mỗi epoch, maxVALID CIDEr/earlier tie, beam5/max20.
- Không SCST, TEST, rerank, AMP, compile, batch64 hoặc chia sẻ đặc trưng trong lượt này. Giữ cacheFP16→computeFP32 như runner cũ; không copy full visual cache.
- Nguồn runner Full pin5eb012279e6fd0b5e47a56710ed5e3efa7449d2f cùng seed/resume overrides đã kiểm; baseline từ matched_visual_baseline. Tensor khởi đầu chung phải bằng nhau; không nạp checkpoint đã học hoặc resume từ B/16/arm khác.

## Input và điều chưa xác nhận

CacheB/32 người dùng đã có. Hai notebook phải kiểm actualheaders trước neural preflight: model B/32,49patch hoặc50token gồmCLS,rawdim768/FP16,rowlayout vàKarpathy IDs/splits đầy đủ. Cache phải phù hợp hình học Resize224×224 khôngcrop; metadata khai báo crop/resolution khác sẽ dừng. Không đọc đặc trưng TEST. Metadata/table IDs được đọc, features đọc lazy theo ảnh. Producer của cacheTâm khác cacheB16 cũ được nêu rõ ở amendment dưới đây; không giả định cùng interpolation/compute precision.

Đường dẫn cache và quota đã nhận ở amendment. Không gọi API tải/run/output hay dùng quota cũ làm số hiện tại. Giới hạn một phiên giữ cơ chế deadline/checkpoint/resume của runner cũ, không thay horizon10epoch. Cap là giới hạn, không phải ETA; không tự restart.

### Input đã được người dùng cung cấp trong lúc triển khai

Quota báo mới30h. TRAIN/VALID: `/kaggle/input/datasets/vuthetam/clip-trainval-features-mscoco-2014/train_visual_features.h5` và `val_visual_features.h5`. TEST: `/kaggle/input/datasets/vuthetam/clip-test-features-mscoco-2014/test_visual_features.h5`, chưa mở/sử dụng trong hai notebookCE này.

Đã đọc source chính thức của Tâm ở commit6f4b1941bcfd1436c80e55939159a690db0d91a1: `script/shared/extract_visual_features.py`, `src/shared/encoder.py`, `src/shared/config.py`, `src/shared/dataset.py`. Producer lưu `features/imgids`, H5attrsmodel_id, không có đầy đủcache_receipt/metadata_json như cacheB16 cũ. Source encoder hiện tại trảlast_hidden_state cóCLS, Resize((224,224))BICUBIC/antialiasTrue và CLIPnormalization; extractorCUDA dùngFP16/autocast rồi lưuFP16. Đây là bằng chứng về source hiện tại, KHÔNG xác nhận độc lập đúngrevision đã tạo H5 cũ. Adapter sẽ kiểmactualheader/model/shape/coverage khi user chạy, mặc định dùng IDKarpathyimgid theo producer vàchỉ chấp nhận một namespace phủ đúngsplit; không suy đoán COCOid. GeometryNoCrop được ghi làproducer-source assumption nếu H5không lưu metadata; metadata mâu thuẫn sẽdừng. B/32cache có thể khác interpolation/precision vớiB16 cũ, do đó giữ đúngrecipe huấn luyện nhưngkhông gọi đây làphépđổi riêngpatchsize dưới cùngproducer/preprocessing. Không trích lại cache khi chưauser yêu cầu.

## Kiểm tra trước giao

Compile/AST mọi cell và nguồn nhúng, SHA/pin/importclosure; so sánh nguyên vòng train, LR/sampler, optimizer, decoder/aggregation/PromptMemory, beam/CE/scoring với nguồn cũ. NumPy/mock kiểm H5headers/CLS/rowIDs/khôngTEST/lazyreads/profile rejection, weights7×7/biên/padding/subject-object, shared cache contract, identity/resume/scope. Không importTorch hoặc chấm metric local. Hai notebook tự chạy lại kiểm NumPy rồi neural preflight haiGPU trước train; staticPASS không thay CUDA/modelPASS. Giữ fullOutput gồm checkpoint/best/optimizer/RNG/cursor vàreviewZIP.

## Amendment sau review baseline run1 — 02/12/2026

ZIP `b32_baseline_seed42_run1_review.zip` dừng ở `prepare/check_header`: model_id không bằng `openai/clip-vit-base-patch32`. Log không ghi actual attribute, nên chưa phân biệt thiếu metadata với cache khác model. CUDA2GPU/NCCL và import đã PASS; chưa neural preflight/train/VALID/checkpoint. Không bỏ guard, không coi shape là bằng chứng xác nhận encoder, không đổi train recipe. Chuẩn bị probe CPU đọc root/dataset attrs, shapes/dtype, ID coverage hai split và ba feature rows/file; không mở TEST, không copy/cache full feature, không tải model hoặc cài package. Dùng kết quả này để quyết định adapter sau, chưa sửa notebook train hoặc cho chạy Full.

User báo cả Logs và Notebook đều trống sau khoảng15phút, chưa có report probe để xác định nguyên nhân. Bản CPU probeV2 thêm cell chỉ print, dấu mốc trước đọc/import và heartbeat20giây trong lúc chờ subprocess; giữ timeout60/600giây. Không kết luận đang tải cache hoặc lỗi Kaggle; các log này chỉ xuất hiện sau khi kernel thực thi cell. Giữ notebookV1 làm bằng chứng; không đổi train/cache identity guard hoặc tạo thí nghiệm mới.

Probe user gửi sau đó đã COMPLETE: TRAIN113287/VALID5000 đều197×768FP16, thiếu model_id, IDs phủ đúngKarpathyimgid và6hàng mẫu hữu hạn/khác0. Đây không phải shape B32/224 được chuẩn bị; chỉ sửa missingmodelmetadata không đủ. Encoder/resolution thực chưa xác định; không tự gánB16 hoặc chuyển197→50. Giữ nguyên notebooks/guard, chờ xác minh nguồn hoặc quyết định tríchcacheB32mới. Xem CPU_PROBE_RESULT.md/json. Không có quyền mới cho GPUcacheextraction/train.

User xác nhận đã gắn nhầmDatasetB16, rồi cung cấp nguồn đúng: `vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/{train,val}_visual_features.h5`; TEST là `vuthetam/clip-vit-b32-test-v-features-mscoco-14/test_visual_features.h5`, chỉ lưu cho chấm sau. Chuẩn bị trainnotebookV2 đổi hai inputTRAIN/VALID, giữ recipe/shape/guard; model_iderror ghi thêmactualvalue/shape. ProbeCPUV3 đổi sang inputmới và outputriêng `b32_actual_cache_header_cpu_probe`. Chưa đọc header thật của inputmới; không cần tríchcachemới, không tự dùngTEST/GPU. Giữ nguyên artifactsV1/V2 cũ và kết quảB16probe, ghi rõ userconfirmation khác độc lậpencoderverification.

ActualB32probe COMPLETE02/12: TRAIN113287×50×768/VALID5000×50×768FP16, exactimgidcoverage theo report,6mẫufinite/nonzero; vẫn thiếu model_id. TrainV3 nhận missingmodel_id chỉ cho đúng snapshot user khai báoB32 đã review: exactpath/filebytes/rawshape/dtype/IDarraySHA/3rowsSHA, sidecar nhúng và SHAsealed. model_id nếu có nhưng khác vẫn từ chối, cache khác/đổi197token/ID/hàngmẫu vẫn từ chối. Không suy model từ shape, không ghi encoder independentlyverified; giữ assumptionResize224/noCrop từ producer, chưa xác minh actualrevision/preprocessing. Recipe/model/sampler/loss/GPU unchanged. Đây là sửa tương thích metadata cho input đã duyệt, không tríchcache/train hoặc mởTEST. Giữ trainV1/V2 làm lịch sử.
