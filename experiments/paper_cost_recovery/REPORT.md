# Hai ô còn trống trong bảng chi phí

| Ô | Kết quả kiểm tra |
|---|---|
| CE RCP-Cap seed43, 10 epoch | **Ít nhất 13.7 giờ** thời gian worker qua v178 và v179. Đây là cận dưới, không phải phép đo đầy đủ. |
| Chấm CLIP của mô hình cơ sở | **Không áp dụng**: cấu hình cơ sở trong bảng không dùng CLIP để rerank. |

V178 ghi đến update 141377: 39073.470806496 giây. Checkpoint ở update 141421, nên còn 44 update không có mốc kết thúc. V179 học tiếp đến update177110 và lưu đủ thời gian worker 10307.045571708 giây. Tổng cận dưới: 49380.516378204 giây = 13.716810105 giờ. Không cộng lại phần log v178 đã được chép vào v179.

Không thể khôi phục số chính xác còn thiếu bằng cách đo checkpoint hiện tại. Chạy lại10epoch sẽ đo một lần train khác. Nếu cần số đo mới trong cùng điều kiện, cần một lượt benchmark riêng do người dùng chạy, với timer cho từng phiên và lưu đủ lúc dừng/resume.

Đề nghị điền CE `≥13,7` kèm chú thích cận dưới; CLIP cơ sở ghi `Không dùng`. Chú thích hai dấu trống cùng là“chưa có phép đo đầy đủ” trước đây không chính xác. Chưa sửa bản thảo. Không chạy Torch, mô hình, scorer hoặc Kaggle.
