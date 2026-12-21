# M2 CE thêm seed 44 và 45

Người dùng yêu cầu hai seed nữa. M2 seed42/v245 và seed43/v232 đã hoàn tất. Chọn 44 và45 để bổ sung hai lần chạy mới, giữ kiến trúc learned aggregation hiện tại. Khảo sát truy hồi khái niệm đang chờ kết quả, chưa đưa vào mô hình huấn luyện.

Giữ CLIP visualB16/cacheH5 trực tiếp, bankB16v130, parallel decoder3/dropout.2, FP32, globalbatch32, per-caption, Accelerate2GPU, CE10/177110updates, sampler image_grouped_seed_plus_epoch, lịch optimizer/scheduler, maxVALIDCIDEr chọn best. Không chọn trên TEST. Seed44 dùng đúng payload đã chuẩn bị trước. Seed45 chỉ mở seed45 trong guard runtime, đổi SEED, cập nhật sourcehash tương ứng. Không đổi công thức mô hình/khởi tạo/huấn luyện.

Mỗi seed có RUN1 và RESUME. Kế thừa cap10.5h/8h là giới hạn phiên, không hứa đủ10epoch trongRUN1. Resume từ toàn bộ Output hoặc API đúng SaveVersion, giữ cursor/optimizer/scheduler/RNG. Guard method/seed/sourceSHA/checkpointSHA có hiệu lực, không khởi tạo lại khi resume lỗi. Cung cấp fresh44/45 để người dùng chạy nếu chưa chạy44, không khẳng định seed44 đã/ chưa hoàn tất khi chưa nhận kết quả.

Agent chỉ static/metadata và mock resume trên dữ liệu nhỏ, không Torch/Kaggle/model. Người dùng tự chạy GPU. Đánh giá TEST và rerank khóa nguồn sau khi nhận checkpoint mới.

## Người dùng chỉnh yêu cầu
Bỏ gói resume, tăng giới hạn mã. Gói hiện tại chỉ2FULL10, WALL_HOURS20h/RUN_TAGfull10 cho44/45. Không thay recipe, không cam kết vượt giới hạn phiên Kaggle. Các bảnRUN1/RESUME cũ giữ lịch sử, không phân phối trongZIPhiện tại.
