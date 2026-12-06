# Khảo sát cặp ưu tiên TRAIN từ Full v202 — output v224

**Hoàn tất phần tự động, nhưng nguồn beam5 không đạt ngưỡng quy mô đã chốt: 285 ảnh có cặp hợp lệ, yêu cầu ít nhất500/5000. Chưa có nhãn người chấm; chưa train DPO/SimPO.** Không đổi ngưỡng sau khi xem kết quả và không xem857 cặp là857 ảnh độc lập.

Người dùng xác nhận output `ducanh3/notebook7bc83c4c76/224`. Nguồn trọng số vẫn là `ducanh3/notebook7bc83c4c76/202`, exportSHA `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`. ZIP SHA256 `86ce0d861187ed6413a7319fd2d6b57e0c234e18fe0ad6fd134d4732ca4c63d2`.

## Cấu hình và kiểm tra

- Đúng5000TRAIN, gồm3655train và1345restval; seed20261206, beam5/max20, frozenFP32/eval/TF32off. Hai T4 chia ảnh độc lập, không DDP/optimizer/rerank/train hoặc VALID/TEST.
- Checkpoint/source18payload/worker/cohort/vocab hashes khớp; source model và beam routine giữ từ notebook đã giao. Cả hai GPU cùng model tensor hash và báo weights unchanged. MỗiGPU đủ2500ảnh,5000ảnh có đủ5câu khác nhau, không câu rỗng/trùng chữ.
- CIDEr dùng PTB và DF toàn113287TRAIN cố định; đúng một thay đổi sốdocument trong scorer. Fixture Kaggle khớp scorer gốc và giữ nguyên điểm khi chấm subset. CHAIR cache được đối chiếu hợp instance và mọi rawreference của5000TRAIN; không dùng YOLO làm nhãn.
-69kiểm tra host standard-library/metadata/text/hash/CRC PASS: replay25000câu,857cặp,285đại diện,5000funnel/strata,CI,statmeans,200A/B+khóa+JPEG nhúng và50second-rater,JavaScript syntax. Không chạy Torch/model/Java/scorer hay unpickle dữ liệu thật trên máy. CIDEr/CHAIR là điểm đã lưu từ Kaggle, chỉ kiểm lại tổng hợp và tính nhất quán.

## Kết quả khả thi

| Phép đo | Kết quả |
|---|---:|
| Ảnh TRAIN | 5000 |
| Ứng viên | 25000 |
| Top1 bị CHAIR gắn cờ | 144/5000 =2,88% |
| Ứng viên bị cờ trong pool5 | 812/25000 =3,248% |
| Ảnh có ít nhất một câu bị cờ | 406 =8,12% |
| Ảnh có cả câu bị cờ và không bị cờ | 374 =7,48% |
| Còn lại sau chênh CIDEr>=10 điểm x100 | 298 |
| Còn lại sau chênh độ dài<=30% | 285 =5,70% |
| Tổng cặp đạt lọc | 857 |
| Gate>=500 ảnh | Không đạt |

Trong406ảnh có cờ,32ảnh có cả5câu bị cờ;4594ảnh không có câu nào bị cờ. Ngay cả bỏ cả hai bộ lọc CIDEr/độ dài, tối đa chỉ374ảnh mixed, vẫn dưới500. Do đó bottleneck chính là nguồn cặp đối lập trong beam5, không phải riêng bộ lọc độ dài. Văn bản5câu khác nhau chưa chứng minh đa dạng ngữ nghĩa.

Tỷ lệ ảnh có cặp5,70%,Wilson95%CI[5,09%;6,38%]. Ngoại suy cùng nguồn và luật sang113287TRAIN khoảng6457ảnh,CI xấp xỉ5767–7225; chỉ là ước tính. Việc không đạt gate thực dụng10% không phải bằng chứng DPO cần tối thiểu10% hoặc6457ảnh không thể huấn luyện; nó có nghĩa nguồn hiện tại chưa đáp ứng quyết định đi tiếp đã đăng ký.

Train/restval có tỷ lệ cờ gần nhau: top1 lần lượt2,9275%/2,7509%,pool5 3,2613%/3,2119%; số ảnh có cặp211/3655 và74/1345. Không chỉ một nguồn split tạo ra toàn bộ cặp.

**CIDEr top1=153,57 là chấm TRAIN với TRAIN-IDF. Không so nó với TEST132,85 để tuyên bố mô hình tăng điểm.**

## Rủi ro nhãn và shortcut

-285chosen dài trung bình10,15token, rejected10,54token (gồm EOS đầu); chênh trung bình−0,393token, trung vị0. Có121chosen ngắn hơn,112bằng,52dài hơn. Relative gap trung bình7,62%. Chênh trung bình nhỏ nhưng vẫn có xu hướng chọn câu ngắn hơn; chưa thể tuyên bố không có shortcut.
-14/285chosen (4,91%) không có từ đối tượng được CHAIR nhận diện. Điều này không đồng nghĩa không mô tả đối tượng: từ ngoài từ điển80lớp hoặc lỗi từ vựng có thể không được tính. Cần xem độ cụ thể và tính đầy đủ khi kiểm thủ công.
-Trong835lượt nhắc đối tượng bị cờ, `dining table` chiếm336 (40,24%); xuất hiện ở rejected của103/285cặp đại diện. Đây là độ tập trung cờ tự động, chưa chứng minh103caption thật sự sai về bàn.
-Có42ứng viên/14ảnh bị cờ lớp`orange`. Ví dụ `an orange cat sitting in a bag on a bed` bị ghi như nhắc đến quả cam dù `orange` là tính từ chỉ màu. Một cặp khác đổi `an orange school bus...` thành `a yellow school bus...`: cờ quả cam không chứng minh lỗi hiện diện đối tượng trong câu rejected. Không khẳng định mọi42cờ đều sai chỉ từ số đếm; ví dụ đủ cho thấy nhãn này không thể tự xem là gold.
-Chosen có CIDEr cao hơn theo luật lọc, chênh trung bình54,58điểm x100/trung vị38,92. Đây là hệ quả có chọn lọc của quy tắc tạo cặp, không phải mức tăng khi huấn luyện.

## Quyết định và phần tiếp theo

1. Giữ nguyên mô hình v202 và các ngưỡng ban đầu; không tự mở DPO/SimPO hoặc sinh toànTRAIN.
2. Chấm200cặp đã khóa để đo nhãn có đáng tin trước khi thêm GPU. Trang chính có đủ200JPEG nhúng được đối chiếu hash/CRC, A/B ẩn điểm/chiều ưu tiên; second-rater có50cặp. Chưa có câu trả lời người chấm.
3. Đọc riêng tie/unclear/đảo chiều, trường hợp màu`orange`, bàn/bề mặt và chosen không được từ điển nhận diện. Giữ toàn mẫu trong mẫu số, không tự xóa lỗi hoặc đổi luật cho đẹp tỷ lệ.
4. Sau kiểm nhãn mới brainstorm sửa nguồn ứng viên: nếu nhãn đủ tốt, có thể đăng ký lượt sampling cùng checkpoint để khảo sát thêm cặp; nếu nhãn không đủ tốt, cần sửa nguồn nhãn trước. Cả hai là đề xuất, chưa được chuẩn bị/chạy tự động từ output này.

## Artifact và giới hạn

-Trang chính Downloads: `PREFERENCE_TRAIN5000_V224_REVIEW.html`; trang người thứ hai: `PREFERENCE_TRAIN5000_V224_SECOND_RATER.html`. File nhãn xuất từ HTML vẫn để người chấm điền. Không gửi khóa tự động cho người chấm.
-Audit chi tiết: `RUN1_RESULT.json`, `RUN1_ZIP_MANIFEST.json`, `RUN1_REVIEW_DELIVERY.json`. Text nguồn ZIP chỉ lưu một lần trong `run1_review_cache/` và không push rawcache.
-Thời gian generation chậm nhất hai GPU446,21s≈7phút26s, **không gồm setup/API/cache/scorer/ảnhreview và không phải thời gian tính quota/toàn notebook**.
-Full113287IDs/lowest-hash selection/DF, checkpoint/pickle/instance archive và fullpatch không nằm đủ trong ZIP review; các bước đó được kiểm qua source và runtime receipts, không tuyên bố đã tính lại toàn bộ trên host. Actual lexical extraction/metric formula không chạy lại local. CHAIR chỉ đo các lớp đối tượng, không xác nhận hành động/thuộc tính/quan hệ hay tính đúng thị giác toàn câu.
-Assistant đã xem thống kê/khóa tự động để audit, vì vậy không là người chấm mù độc lập của bộ này. Không tự sinh nhãn người chấm hoặc khẳng định nhãn chính xác>=90%.
