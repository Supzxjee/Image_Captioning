# Baseline CE seed42 + rerank

User chạy M2seed44 và yêu cầu Baseline+rerank. Dùng matchedparallel3 BaselineCE42v188best9, TESTv189 đã sinh5000ảnh×5beam. SHAcheckpoint1eade1fc…, giữ exactcandidates/vocab/refs/receipts. Không train, không decodecaption mới. Baselinecontrol CIDEr119.9613443/CHAIRs5.22%; đối chiếu toàn bộ metric với kết quả lịch sử trước nhận kết quả mới.

Tái sử dụng pipeline đã chạy M2CE42rerank. Cùng CLIPB16/revision/SHA, cùng detectioncacheSHA498825da…, cùng minmax/length rules trong mã, D/C/O=.3/.4/.3 cố định. Hai đầu ra decoder_rank0 và clip_object_fixed. Không chọn trọng số hay ứng viên bằng reference. Không thêm SCST/M2/M3 vào captioner. Chấm8metrics+Recall/NLL lịch sử cùngcaptioner, lưucandidatescores/captions/CHAIRperimage để phân tích sau.

Agent kiểmtra metadata/25000candidates/sourcehashes/guardnegativecases/static, khôngTorch/model/scorer local. User chạyKaggleT4x2/Internet cùng2DSmscoco-2014 vàobjectdetectionecache. Gói publicbeam chỉ chứa caption/token/metadata, khôngweight/ảnh/tokenđăngnhập.
