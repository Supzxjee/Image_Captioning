# Baseline CE43/44, TEST với và không rerank

Người dùng yêu cầu đối chứng Baseline43/44 cùng DCO.3/.4/.3 như M2. CE43 đã hoàn tất nguồn ducanh2403/baseline-ce-seed43-fresh-ce10/3, best8SHA1014204e…. Người dùng xác nhận Baseline CE44 chưa train. Chuẩn bị fresh CE44 đủ 10 epoch, TEST+RR43 và TEST+RR44 đọc whole completed output qua API exactversion hoặc mountedroot. Không đoán bestepoch44, không dùng SCST làm CE.

Binding kiểm seed/method/recipe/sourceSHA, full10/177110updates, maxVALIDCIDEr tieearliest, best/latestSHA. Baseline decoderparallel3/dropout.2/29.553424M, vocab10000/FP32/beam5/max20/TEST5000; model bytes lấy đúng baselineparent và kiểm với train source. RR giữ cùngCLIP/detector/selector/scorers vớiM2. Hai đầu ra top1 vàRR, khôngtrain trongevaluation. Cap4h, giữbeam/top1/candidatescores đểrecoverCPU.

NếuBaseline44chưatrain, notebookfresh44FULL10cap20h là lựa chọn đãchuẩnbị; capmãkhôngkéo dài phiênKaggle. Chưa coi có kết quả cho tới khiuserchạy vàgửireview. Hostchỉstatic/mockmetadata, khôngTorch/model/scorer.

## Quyết định review trước phân phối

- Giữ nguyên payload train44, decoder, vocab, FP32, beam và toàn bộ code chọn/chấm rerank của M2. Chỉ sửa wrapper và metadata phục vụ audit.
- CHECKPOINT_ROOT phải là thư mục toàn bộ output CE hoàn tất, có identity/progress/source/best/latest receipts và hai checkpoint; không nhận best.bin đơn lẻ.
- Giữ source_receipt.json mô tả payload nhúng ban đầu. Sau khi ghi CE_BINDING.json và thay REPLAY_RECEIPTS.json bằng SHA checkpoint đã bind, ghi runtime_source_receipt.json: SHA thực tế của từng file trong SOURCE và bản bảo tồn Output/source. Kiểm file ngoài hai metadata binding không bị đổi. Hash runtime không bị trình bày thành hash payload ban đầu.
- NLL lưu riêng ở captioner_NLL, chỉ gắn NLL trong policy decoder_rank0 để tương thích top1. Không gắn NLL captioner vào clip_object_fixed: chưa có lượt NLL cho câu rerank được chọn.
- Kiểm stdlib/static/metadata/mock trước phát hành; không tự chạy Torch, mô hình, CUDA, Kaggle hoặc scorer. Thêm protocol vào Sheet với trạng thái PREPARED, chưa có số thực nghiệm mới.

## Amendment — gộp train44 và TEST/rerank theo yêu cầu người dùng

Người dùng yêu cầu tích hợp rerank vào file train. Notebook train44 sẽ tự chạy TEST top1 và DCO rerank sau CE10 hoàn tất, bind best theo VALID từ output vừa tạo trong cùng phiên. Giữ nguyên payload training và evaluation đã kiểm; chạy evaluation trong Python subprocess riêng để không lẫn module/cache giữa hai giai đoạn. Không tải lại checkpoint qua API, không cần Secret; thêm Dataset objectdetectionecache và JPEG từ đầu. Phần eval nén kèm SHA để notebook dưới 1 MB.

Giữ cap tổng20h đã giao; eval dùng tối đa4h và không vượt thời gian còn lại. Đây không phải cam kết Kaggle cấp phiên20h. Nếu CE chưa đủ hoặc hết giờ, không chấm checkpoint dở; giữ output/review CE và dùng notebook eval rời khi cần. Nếu eval lỗi, giữ CE10/best và các artifact eval, không train lại. Xuất review gộp có prefix train/test và trạng thái tách biệt; chưa có thực nghiệm mới. Cập nhật hai dòng PREPARED44 hiện có trên Sheet, không tạo lượt mới.
