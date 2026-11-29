# Pilot M3 có lựa chọn bỏ qua prompt — kết quả29/11/2026

**Hai nhánh đã hoàn tất, nhưng chưa đạt điều kiện để mở rộng thí nghiệm. Giữ mô hình v202 hiện tại.** Nguồn Save Version của lượt pilot đang chờ người dùng xác nhận; parent cố định là `ducanh3/notebook7bc83c4c76/202`, export SHA`5373f580…`.

## Cấu hình và phạm vi

Hai nhánh cùng trọng số gốc v202, cùng16.000 ảnh TRAIN/caption đầu tiên đã cache,500 update CE, chỉ M3 được cập nhật; M2/projection/decoder và bank giữ nguyên. GPU0 chạy đối chứng, GPU1 chạy nhánh null độc lập, mỗi nhánh batch32; không phải DDP hoặc SCST mới. Nhánh null có thêm1040 tham số hiệu dụng. Chấm cùng VALID1000, beam5/top1, không rerank/TEST. CIDEr tính IDF trên subset1000, không so số tuyệt đối với TEST/VALID5000.

## Kết quả

Các điểm caption và CHAIR/recall nhân100. NLL và độ dài giữ đơn vị gốc.

| Thang đo | V202 gốc | M3 gốc + CE500 | Null trước CE | Null + CE500 |
|---|---:|---:|---:|---:|
| BLEU-1 | 81.8954 | 82.0609 | 81.7222 | 82.0454 |
| BLEU-4 | 40.3888 | 40.0940 | 40.1502 | 40.2649 |
| ROUGE-L | 59.8437 | 59.7347 | 59.7293 | 59.8307 |
| CIDEr | 134.7595 | 134.7725 | 134.2089 | 134.9339 |
| CHAIRs (%) | 5.7000 | 6.3000 | 5.9000 | 6.3000 |
| CHAIRi (%) | 3.7688 | 4.0565 | 3.8945 | 4.0565 |
| Recall (%) | 46.4052 | 47.2144 | 46.3119 | 47.1833 |
| NLL | 4.0001 | 3.7368 | 3.9952 | 3.7406 |
| Số từ/caption | 8.8040 | 8.9430 | 8.7900 | 8.9380 |

## Diễn giải và quyết định

- So hai endpoint: null chỉ hơn đối chứng0,1614 điểm CIDEr;95%CI ghép cặp[-0,5085;+0,8564] chứa0. CHAIRs đều6,30%, CHAIRI đều4,0565%; giảm2 caption bị cờ nhưng tạo2 cờ mới, tổng vẫn63/1000. Hai endpoint khác50 caption, không phải sinh câu giống nhau hoàn toàn.
- So với v202 gốc trên đúng1000 ảnh: CIDEr134,7595→134,9339(+0,1743), nhưng CHAIRs5,70%→6,30%, số cờ57→63. Cả hai nhánh CE đều hết7cờ cũ và thêm13cờ mới. Nhánh mới chưa cải thiện đồng thời chất lượng và hallucination; không thay v202.
- Nhánh null lúc chưa học làm CIDEr giảm0,5506 so v202. Sau học nó phục hồi0,7249; không được gọi toàn bộ mức phục hồi này là gain kiến trúc vì một phần bù thay đổi đầu ra ban đầu. Difference-in-differences CIDEr+0,7120 chỉ mô tả quỹ đạo hai nhánh, chưa chứng minh lợi ích cuối cùng.
- NLL giảm4,0001→3,7368/3,7406 ở cả hai nhánh nhưng không kéo theo giảm CHAIR. Đây là phân biệt giữa khớp caption tham chiếu theo teacher forcing và chất lượng câu tự sinh.
- Attention dành cho null trong các patch có prompt giảm: đối tượng13,38%→2,74%, quan hệ9,17%→6,41%. Không có bằng chứng bỏ qua toàn bộ prompt; các số này là khối lượng soft attention trung bình, không phải tỷ lệ prompt bị loại. Chưa có nhãn cho biết lúc nào prompt sai, nên chưa thể nói cơ chế đã học phát hiện prompt nhiễu.
- Tiêu chí đã chốt yêu cầu CHAIRs giảm ít nhất0,5điểm phần trăm so đối chứng. Thực tế giảm0, nên continuation gateFAIL. Dừng scale-up công thức localCE/null hiện tại; không tự thêm update, train10epoch hoặc chuyển sang TEST để tìm một kết quả thuận lợi. Điều này không bác bỏ mọi phương án optional attention hoặc huấn luyện từ đầu.

## Kiểm tra và giới hạn

125 kiểm tra metadata/text/NumPy PASS:109file ZIP đọc một lần/cache;42sourceSHA khớp;500update và16.000events/nhánh; cùng cohort, frozen-host hashes, source và runtime;1000caption mỗi điểm, CHAIR counts, CIDEr mean, NLL/tokens và10000bootstrap resamples được tính lại từ số đã lưu. Quan trọng:1000caption v202-before khớp hoàn toàn với output VALIDv202 đã audit trước đây. Native-off exact, real-only vs native, empty/padded invariance, zero-value/output-bias và gradient guard đã PASS trên Kaggle. Relation null gradient bằng0 ở batch preflight8ảnh không chứng minh toàn lượt không học; không có binary trong ZIP để kiểm lại độ thay đổi từng tensor.

Agent không chạy Torch/mô hình, không giải pickle trọng số, không chấm lại bằng metric scorer hoặc chạy Kaggle. Một seed,500update M3-only sau SCST2, VALID đã dùng phát triển, chưa đánh giá full training; CHAIR chỉ đo nhóm đối tượng COCO, không xác nhận thuộc tính/hành động/quan hệ. Các thay đổi cờ chưa được người chấm ảnh xác minh. Worker control1690,45s/null1684,62s gồm học, đánh giá trước/sau và hashing; không phải train-only, thời gian toàn notebook hay quotaGPU.

Giữ toàn bộ output và checkpoint hai nhánh để audit; không đưa vào pipeline cuối ở thời điểm này. [Audit](audit_run1.py), [số liệu](RUN1_RESULT.json), [manifest](RUN1_ZIP_MANIFEST.json).
