# Chạy M2-only v232 — hai epoch beam SCST

Notebook local: `M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb`.
Bản phát hành trực tiếp trong Downloads cùng tên. Không cần tải từ GitHub.

1. Import notebook vào Kaggle; bật **GPU T4 x2**, **Internet ON**.
2. Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền xem notebook nguồn của Ngân. Đây là token Kaggle, không phải API key OpenAI. Không dán token vào code/chat.
3. Add ba Dataset:
   - `ducanh3/csa-scst-full-karpathy-cache-v1`
   - `ducanh2403/visual-cache`
   - `vuthetam/mscoco-2014`
4. Chạy Save Version — Run All. Đường dẫn mặc định ở cell cấu hình. Checkpoint đã khóa `ducanh3/notebook7bc83c4c76/232/best.bin`, epoch8, SHA `efe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5`. Không cần attach Output v232; không thay bằng checkpoint cuối epoch10.
5. Gửi `m2_only_v232_seed43_beam_scst2_run1_review.zip`; giữ **toàn bộ Output**, nhất là `checkpoint.bin`, `epoch1/`, `epoch2/`, receipt và mã nguồn.

## Cấu hình đã giữ

| Thành phần | Giá trị |
|---|---|
| Captioner | M1/M2 + parallel decoder3, M3 đã bỏ;49.239.288 tham số học |
| Checkpoint CE | Seed43, đủ10epoch; best8 chọn theoVALID |
| Seed SCST | 4342; cộng rank như baseline |
| SCST |2epoch, mỗi epoch113.287ảnh/3.541updates; tổng7.082updates |
| Reward |CIDEr-D, advantage so với trung bình5beam; khôngCE/objectreward |
| Beam |5, tối đa20token, denominator20 |
| Optimizer |Adam4e-6, betas(.9,.99), eps1e-8, weight_decay0; khônggradientclipping |
| Batch/precision |Global32;2GPU×local4×accum4;FP32,noTF32 |
| Thứ tự dữ liệu |Fullcache gốc, mỗi ảnh một lần/epoch, khôngshuffle/replacement |
| Đánh giá |VALIDepoch1/2 và TESTepoch2 cố định; lưu5ứngviên; khôngrerank |

Ngân hàng danh từ/động từ nằm trong checkpoint; không cần gắn Dataset bank/prompt riêng. Các semantic array có sẵn trong cache chỉ được kiểm tra khi staging; M2-only không đọc chúng vào captioner và không chạy detector. TRAIN patches được đọc từ cache, không sao chép full TRAIN H5.

## Giới hạn phiên và lỗi

`WALL_HOURS=10` là stopcap của toàn notebook như bản baseline, không phải thời gian chạy dự kiến hoặc số giờ quota. Preflight đo throughput/memory, kiểm beam và gradient rồi bỏ toàn bộ update thử; tiến trình train nạp lại CEbest. Nếu gần hết giờ sẽ lưu checkpoint SCST; không tự khởi động lại hoặc đổi công thức. Giữ output và gửi review để chuẩn bị resume bằng API đúng version; nếu đã gắn whole prior SCST output thì dùng `RESUME_ROOT` và `RUN_TAG` mới. Resume giữ Adam/RNG/cursor và kiểm source/software identity.

Hai export epoch vẫn được giữ nếu CPU metrics lỗi. Không train lại chỉ vì SPICE/CHAIR lỗi. Không chọn epoch hoặc thay trọng số theo TEST. TEST đã được quan sát trong nghiên cứu trước đó, không mô tả phép đánh giá này là tập TEST hoàn toàn chưa từng xem.

## Đã kiểm tra và chưa kiểm tra

- Sáu nhóm kiểm tra: compile mọi cell/payload, source serialization hai kiểu reader, SHA nguồn baseline/CEv232, thuật toán update/optimizer so với baseline thực tế, mock metadata từ chối sai model/seed/hash/bankshape, counters và resume.
- Chưa chạy notebook, Kaggle, CUDA, Torch, forward/backward, official scorer hoặc tải binary checkpoint. Những bước này do người dùng chạy; kiểm tra static không bảo đảm runtime/GPU thành công.
