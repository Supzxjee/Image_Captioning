# Tổng hợp CE ba seed theo phạm vi đã giao

Hoàn tất mục tiêu trong bàn giao: Baseline và M1+M2, mỗi mô hình seed42/43/44 và hai policy top1/rerank. Dùng kết quả đã audit, không chạy lại model/scorer hoặc đưa M3/SCST vào bảng. Đối chiếu cùng TEST5000 IDs/references/vocab/scorer/Java archives/CLIP assets/image SHA/detector/GT/beam5/max20/FP32/không length-normalization/DCO=.3/.4/.3 trước tổng hợp.

Tính9metrics từ fullprecision RESULT.json, nhân100 và sampleSD(ddof1,n3) giữa các lượt; không pooling15kảnh. So kiến trúc cùng seed/cùngpolicy; so rerank trong mỗi model/cùngseed. Báo cả độ đo giảm, không dùng TEST chọn weights/fallback. Đây là thống kê mô tả được giao, không thêm GPU/ngân sách/kiểm định significance/claimnovelty. Giữ giới hạn cross-CUDA CE43, audit training44 chưa đủ và TEST lịch sử đã tiếp xúc. Không sửa manuscript.
