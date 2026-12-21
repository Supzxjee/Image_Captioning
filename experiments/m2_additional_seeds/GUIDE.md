# M2 CE seed44 và45, chạy đủ10epoch

Dùng M2_CE_SEED44_FULL10_2GPU.ipynb và M2_CE_SEED45_FULL10_2GPU.ipynb. WALL_HOURS=20 cho cả hai, chạy đến hết10epoch nếu phiên Kaggle còn hoạt động. Đây là giới hạn trong mã, không kéo dài thời lượng nền tảng cấp.

T4x2, Internet ON. Gắn đủ ba Dataset ducanh2403/visual-cache, vuthetam/mscoco-2014, ducanh2403/csa-semantic-banks-v130. Không cần Secret hay checkpoint đầu vào. Cấu hình CE10/global32/FP32/percaption/decoder3/dropout0.2/learnedaggregation giữ nguyên. Best theo CIDErVALID.

Gói ZIP mới chỉ chứa hai notebook FULL10 và hướng dẫn này. Các bản RUN1/RESUME cũ được lưu trong lịch sử, đã được thay thế cho yêu cầu hiện tại. Giữ toàn bộ Output sau khi chạy. Đã kiểm tra tĩnh và mock metadata, chưa chạy mô hình/CUDA trênhost.
