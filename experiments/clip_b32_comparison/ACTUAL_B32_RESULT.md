# Cache B/32 đúng nguồn — 02/12/2026

User probeV3 hoàn tất: TRAIN113287×50×768, VALID5000×50×768, FP16/chunks1ảnh/khôngnén. Hai split có ID duy nhất và phủ đúng Karpathyimgid theo report; COCO JSON SHA khớp. Sáu hàng mẫu hữu hạn, khác0. BỏCLS1lần còn49patch cho lưới7×7. Source probe SHA khớp commit600412e. Không có inference/train/TEST hoặc fullfeaturecopy.

H5 thiếu model_id, nên trainV2 vẫn sẽ từ chối. V3 sửa tương thích cho đúng cache user đã khai báoB32: sidecar B32_REVIEWED_CACHE.json nhúng/sealSHA chứa exactpath/filebytes/shape/dtype/IDarraySHA/ba hàng mẫuSHA mỗi file. Thiếu model_id chỉ được nhận nếu mọi fingerprint khớp; model_id hiện diện nhưng khác, thiếucoverage, đổiID/rows,197token/B16,metadata crop hoặc khácdtype vẫn từ chối. Không viết metadata giả vào H5 và không suy encoder riêng từ shape. Trong kết quả ghi identity_basis là khai báo user kèm reviewed snapshot, encoder_independently_verified=false. GeometryResize224/noCrop và revision/preprocessing vẫn là giới hạn đã công bố từ nguồn producer.

Hai notebook trainV3 giữ nguyên architecture/CEloop/LR/optimizer/sampler/seed/globalbatch/dropout/FP32/DDP/tail/VALIDCIDEr/beam như đã duyệt. 50static/sourcechecks và42NumPy/mocktests PASS, gồm tích hợp prepare với missingmodel_id và fingerprint rejection. Không chạy Torch/model/scorer/Kaggle local. Không cần probeCPU nữa; người dùng chạy GPUpreflight/main trong notebookT4×2/InternetON, giữ cả Output và gửi reviewZIP. Full vẫn cần bank130/prompt175B16 như cũ. TEST path chưa mở hoặc configuretrain.

Giới hạn: kiểm consistency của report/sidecar/source, không đọc độc lập H5local hoặc toàn bộfeaturearray; fingerprintmẫu không bằng fullH5hash. CPUprobeversion/notebook chưa được user cung cấp. Xem ACTUAL_B32_RESULT.json và DELIVERY_V3.json.
