# CPU cache probe — 02/12/2026

**User xác nhận sau audit:** đã gắn nhầm DatasetB16. Các quan sát197token bên dưới thuộccacheB16 đó, không phải DatasetB32 mới user vừa gửi. Dùng inputmới trong trainV2/CPUprobeV3; chưaheader thật inputmới. Không tríchcachemới hoặc bỏguard.

Report đã hoàn tất, không chạy mô hình/train/TEST hoặc chép full features. TRAIN là113287×197×768, VALID là5000×197×768, FP16, chunks1ảnh, khôngnén. Cả hai H5 chỉ có rootattrs chunk_rows/feature_layout; thiếu model_id/resolution/preprocessing. Ba hàng/file hữu hạn và khác0. IDs duy nhất, phủ đúng Karpathy imgid theo report; không phải COCOid. COCO JSON SHA khớp nguồn cũ.

Trước khi user xác nhận, audit chỉ kết luận cache không đáp ứng notebook B32/224 (50token cóCLS hoặc49patch). B32 mặc định cópatch32/image224/hidden768 theo config chính thức:224/32=7ô mỗi cạnh; B16/224 có14ô.197token phù hợp14×14+CLS nếu layout theo source, nhưng shape không tự xác minh encoder. NhãnB16 hiện được user xác nhận, không phải suy ra riêng từ shape. Không đổi tên cache, bỏ guard hoặc lấy49token đầu để giả làm B32.

Đã chuẩn bị hai notebook trainV2 với input `vuthetam/clip-vit-b32-trainval-v-features-mscoco-14`, giữ recipe/guards; CPUprobeV3 kiểm input này trướcGPU. TEST `vuthetam/clip-vit-b32-test-v-features-mscoco-14` chỉ lưu cho chấm sau. Chưaheader thật inputmới; không cần tríchcachemới khi user đã có. Không tự chạy GPU/train/TEST. Không có số liệu chất lượng caption mới. Artifact hoàn tất không giải thích chắc chắn màn hình Logs/Notebook trống trước đó; report không ghi timing. Save Version/owner của CPU probe chưa được xác nhận.

Giới hạn audit: chỉ kiểm consistency text/metadata/source hashes; không đọc H5 thật local, không xác minh độc lập toàn bộ IDs hoặc feature arrays. SHA mẫu là receipt từ probe, không hash full H5. Xem CPU_PROBE_RESULT.json và cache text đóng dấu SHA đi kèm.

Nguồn config: https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/config.json và https://huggingface.co/openai/clip-vit-base-patch16/raw/main/config.json.
