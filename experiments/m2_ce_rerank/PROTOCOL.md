# M2 sau CE + rerank — 17/12/2026

Người dùng yêu cầu chấm M2 sau CE + rerank để cập nhật tóm tắt. Dùng seed42/v245 best9, khớp bảng CE của bài, không thay bằng CE43v232. Tái dùng 25.000 ứng viên và receipts của TEST outputv248 đã lưu. CheckpointSHA3fe31a92…, không cần tải weights hoặc decode lại. CLIP B16/pinnedrevision + detectorcacheSHA và D/C/O=.3/.4/.3 giống SCSTrerank. Tham chiếu chỉ dùng chấm. Báo đủ8metrics+Recall+NLL, đối chiếu top1 với kết quả v248. Không tự chạy GPU/model/scorer local; người dùng chạy notebook T4x2, Internet, haiDataset mscoco-2014/objectdetectionecache. Chưa có kết quả rerank.

## Bài chỉ dùng CE — đã được người dùng chốt

Chuẩn bị bảy tổ hợp CPU trên đúng CE245 seed42 và cùng 25000 ứng viên TEST248. Giữ tỷ lệ 3/4/3 và quy tắc hòa như trước. D/DCO là mốc kiểm tra. Không train/CLIP/decode lại. Chọn ví dụ định tính từ CE42 và mô hình cơ sở CE42, không chuyển câu từ SCST43.

## Sửa lỗi object_mentions trong kiểm tra đối chiếu

Người dùng báo KeyError ở nhánh D. Nguyên nhân metadata gốc có tổng số đối tượng trong counts, còn scorer mới dùng số đối tượng/câu. Bổ sung historical.object_mentions = counts.object_mentions / counts.images cho D và DCO. Giữ nguyên kiểm tra dung sai cho toàn bộ chỉ số. Thêm regression test thực thi chính biểu thức đối chiếu với hai mốc có sẵn, kiểm tra thay đổi số liệu vẫn bị phát hiện. Không chạy scorer/model local.
