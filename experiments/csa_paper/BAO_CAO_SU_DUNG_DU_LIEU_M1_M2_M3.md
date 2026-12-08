# Báo cáo sử dụng dữ liệu trong quá trình phát triển mô hình M1–M2–M3

Cập nhật ngày 08/12/2026. Báo cáo tổng hợp protocol, mã nguồn, lịch sử checkpoint và kết quả đã lưu. Người thực hiện xác nhận các lượt chấm TEST định kỳ nhằm theo dõi tiến độ và báo cáo tuần với giảng viên. Mục đích này được ghi nhận theo xác nhận hiện tại; không viết lại thành một quyết định đã được ghi trước trong mọi protocol cũ.

## 1. Phân chia dữ liệu và vai trò

Nghiên cứu sử dụng phân chia MS COCO Karpathy: 113.287 ảnh TRAIN (train và restval), 5.000 ảnh VALID và 5.000 ảnh TEST. TRAIN phục vụ xây dựng ngân hàng ngữ nghĩa và huấn luyện. VALID phục vụ theo dõi chất lượng, chọn checkpoint và kiểm tra các đề xuất cải tiến. TEST được dùng đánh giá kết quả tại các mốc đã có mô hình để báo cáo tiến độ và so sánh các cấu hình.

Chấm TEST để báo cáo không tự động đồng nghĩa với chọn thiết kế theo TEST. Cần có bằng chứng cho thấy điểm TEST được dùng làm tiêu chí quyết định mới kết luận đã tối ưu trên TEST. Tuy nhiên, do TEST được xem nhiều lần, không mô tả đây là tập chỉ được mở một lần sau khi nghiên cứu kết thúc.

## 2. Xây dựng và huấn luyện M1–M2–M3

**M1 — xây dựng ngân hàng ngữ nghĩa.** Danh từ và động từ gốc được trích từ caption TRAIN, gồm train và restval. Mã xử lý lemma loại các split khác. Các prompt mẫu được mã hóa bằng CLIP để tạo ngân hàng danh từ và động từ; không sử dụng caption VALID hoặc TEST để lập danh sách lemma trong quy trình đã kiểm tra.

**M2 — kết hợp ngữ nghĩa với đặc trưng thị giác.** Các tham số học được của phép tổng hợp véc-tơ ngữ nghĩa, các khối chú ý và cơ chế kết hợp được cập nhật qua mục tiêu sinh caption trên TRAIN. Các véc-tơ ngân hàng và đặc trưng CLIP đã cache được sử dụng theo cấu hình cố định. VALID được dùng đánh giá định kỳ, không tham gia cập nhật gradient trong runner đã kiểm tra.

**M3 — bổ sung prompt đối tượng–quan hệ gắn vùng.** Prompt riêng ảnh được tạo từ dự đoán đối tượng, quan hệ và liên kết ROI. Caption tham chiếu của ảnh VALID/TEST không được dùng làm prompt đầu vào theo protocol đã kiểm tra. Slot MLP và adapter chú ý học trên TRAIN cùng mô hình sinh caption. Việc có cache đặc trưng hoặc prompt cho VALID/TEST phục vụ suy luận không đồng nghĩa với huấn luyện trên các tập đó.

## 3. Chọn checkpoint và thử nghiệm cải tiến

Các lượt CE của mô hình cuối dùng lịch 10 epoch, đánh giá CIDEr trên VALID sau từng epoch. Checkpoint có CIDEr VALID cao nhất được giữ, trường hợp bằng nhau ưu tiên epoch sớm hơn. Kết quả đối chiếu:

| Cấu hình Full | Seed | Epoch được chọn | Tiêu chí |
|---|---:|---:|---|
| M1–M2–M3 sau CE | 42 | 9 | CIDEr VALID cao nhất |
| M1–M2–M3 sau CE | 43 | 8 | CIDEr VALID cao nhất |
| M1–M2–M3 sau CE | 44 | 7 | CIDEr VALID cao nhất |

History VALID và receipt của seed 43/44 khớp quy tắc này; metadata seed 42 cũng ghi rõ quy tắc chọn. Trong các nguồn đã kiểm tra, không thấy thay checkpoint CE bằng một epoch khác vì có điểm TEST tốt hơn.

Nhiều thử nghiệm cải tiến được đánh giá trên VALID: pilot CE kết hợp SCST 500 và 2.500 update; SCST thuần 1.000, 1.500 và 3.000 update; prompt-guided beam và prompt-contrast beam. Lượt SCST 3.000 update có kết quả không đạt tiêu chí tiếp tục trên VALID. Các ví dụ này cho thấy có sử dụng VALID thực tế trong quá trình quyết định, không chỉ ghi quy tắc trên giấy.

## 4. Vai trò của các lượt TEST trong lịch sử

Từ khi đưa prompt gắn vùng vào hệ thống, TEST đã được chấm ở nhiều mốc: CONTROL/PROMPT đời đầu, bank + prompt trên CLIP patch, bản strength gate, mô hình per-caption cuối, các seed và các endpoint SCST đã hoàn tất. Theo xác nhận của người thực hiện, những lượt này phục vụ báo cáo tuần và theo dõi kết quả.

Mỗi lượt cần phân biệt checkpoint đã khóa trước khi chấm với quyết định phát triển tiếp sau đó. Ví dụ, các bản bank + prompt và strength gate đều chọn best bằng VALID rồi mới chấm TEST. Kiến trúc per-caption cuối cũng chọn best epoch 9 trên VALID trước khi đánh giá TEST. Việc các phiên bản tiếp theo được phát triển sau những lượt báo cáo đó chưa đủ để quy rằng từng thay đổi kiến trúc được chọn vì điểm TEST.

Dù vậy, không thể chứng minh toàn bộ quá trình hoàn toàn độc lập với kết quả TEST chỉ từ quy tắc chọn checkpoint. Một số mốc đã xem TEST trước khi mở hướng tiếp theo, chẳng hạn thử beam-SCST epoch 2 sau khi đã có TEST của epoch 1. Nên ghi nhận đây là đánh giá TEST lặp lại trong quá trình nghiên cứu; không tự suy thành có gradient/nhãn TEST đi vào quá trình học, cũng không khẳng định mọi quyết định đều chỉ dựa trên VALID.

## 5. Reranking và nguồn gốc các lựa chọn

Trọng số D/C/O = 0,3/0,4/0,3 đã xuất hiện trong tài liệu Q-Former cũ với ghi nhận nguồn validation, sau đó được giữ cố định ở các protocol đánh giá M1–M2–M3. Khảo sát v190 và v229 đều dùng VALID và giữ lại bộ gốc. Đây là các kiểm tra hồi cứu, không được mô tả thành bằng chứng tái dựng đầy đủ lần chọn trọng số đầu tiên trước mọi lượt TEST.

V229 chia đúng 5.000 ảnh VALID thành TUNE 2.000 và CHECK 3.000 ảnh, không giao TEST. Không có thay đổi trọng số sau kết quả v229. Đối với K = 150, giới hạn slot và ngưỡng IoU, đã có các giá trị cố định trong protocol trước những lượt đánh giá tương ứng; chưa tái dựng đầy đủ mọi lựa chọn ban đầu. Không tìm thấy phép tìm kiếm trên TEST cho các thông số này trong những nguồn đã kiểm tra, nhưng không dùng sự vắng mặt đó làm chứng nhận tuyệt đối.

## 6. Kết luận

Quy trình được xác nhận là: **TRAIN để xây dựng ngân hàng và học tham số; VALID để chọn checkpoint và kiểm tra nhiều đề xuất; TEST để đánh giá và báo cáo các mốc kết quả.** Chưa có bằng chứng trong các nguồn đã kiểm tra cho thấy checkpoint CE hoặc các thông số của kiến trúc M1–M2–M3 cuối được chọn bằng một phép tìm kiếm trên TEST.

Các lượt TEST định kỳ không tự động chứng minh có tối ưu trên TEST. Đồng thời, vì đã xem kết quả nhiều lần, báo cáo cần minh bạch lịch sử này và không gọi TEST là tập hoàn toàn chưa từng được xem. Các lượt bổ sung seed và SCST cùng seed sẽ tăng độ chặt chẽ của phép so sánh; chúng không thay đổi lịch sử đánh giá đã có.

## Tài liệu đối chiếu

Chi tiết timeline và nguồn được lưu tại `M1_M2_M3_SPLIT_HISTORY_AUDIT_2026-12-08.md` và `M1_M2_M3_SPLIT_HISTORY_SOURCES.json`. Các nguồn chính gồm mã lọc lemma TRAIN, runner CE, history/receipt Full ba seed, protocol prompt pilot/TEST, kết quả SCST VALID và protocol beam-SCST hai epoch. Đây là kiểm tra tài liệu và metadata, không chạy lại mô hình, scorer hoặc Kaggle, không sửa bản thảo bài báo.
