# Khảo sát khả thi cặp ưu tiên TRAIN — v1

Chốt 06/12/2026 sau khi người dùng đồng ý bản phản biện kế hoạch. Ngân sách tài khoản báo còn 30 giờ; chỉ chuẩn bị notebook, người dùng tự chạy. Không huấn luyện DPO/SimPO, không sửa bản thảo, không dùng VALID/TEST để chọn cặp.

## Câu hỏi và giả thuyết

Full v202 có đủ ảnh TRAIN chứa cả câu bị CHAIR gắn cờ và câu không bị cờ, với chênh chất lượng rõ và nhãn kiểm thủ công đáng tin, để đáng thử một pilot học ưu tiên hay không? TRAIN có thể ít cờ hơn do đã được học CE và SCST; đây là giả thuyết chưa đo. Khảo sát khả thi không chứng minh DPO/SimPO sẽ tăng CIDEr hay giảm ảo giác.

## Khóa trước khi sinh câu

- Nguồn `ducanh3/notebook7bc83c4c76/202`, export `pilot_checkpoint.bin`, SHA256 `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`. Không fallback latest hay checkpoint khác.
- Karpathy TRAIN = 113287 ảnh thuộc train/restval. Chọn 5000 ID không hoàn lại bằng xếp SHA256 của `20261206:<coco_id>`, lấy 5000 đầu; độc lập thứ tự metadata, lưu IDs/split/refs/digest trước model. Seed sinh và chấm thủ công 20261206.
- Full B/16, nguyên kiến trúc/bank/prompt/ROI cache, eval FP32, tắt TF32/dropout, beam5, tối đa20 token mới, không sampling/rerank. Hai GPU chia ảnh độc lập, không train/DDP. Lưu đủ5beam, tokenIDs, tổng log-prob, length tính token mới gồm EOS đầu nếu có, loại BOS/PAD, cờ truncated.
- Dùng readonly full SCST Dataset `ducanh3/csa-scst-full-karpathy-cache-v1`; không copy/re-extract toàn bộ patches. Metadata và mapping được kiểm SHA/shape; không tuyên bố rehash toàn patch dung lượng lớn.
- Khóa Karpathy metadata SHA `2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d`. Mọi caption tham chiếu TRAIN được dùng; không giả định đúng5 nếu metadata có6.
- Scorer `pycocoevalcap==1.2`, PTBTokenizer, Cider(n=4,sigma=6). DF/IDF tính một lần từ toàn113287 ảnh TRAIN, mỗi ảnh là một document với hợp ngram của tất cả refs. Giữ công thức scorer; chỉ thay số document ở compute_cider bằng số TRAIN cố định. Lưu source SHA và receipt của đúng một thay đổi, kiểm so với scorer gốc trên fixture ở Kaggle. Không dùng reward tokenizer SCST thay PTB. Điểm raw và raw*100 lưu tách. Đây là TRAIN-IDF diagnostic, không đồng nhất tuyệt đối với điểm TEST-IDF trong bài.
- CHAIR dùng đúng chair.py/pickle được khóa từ full cache. Tái dựng hợp instance+mọi reference selected TRAIN theo chính caption_to_words và đối chiếu cache; YOLO không là nguồn nhãn. Official COCO train/val2014 instance hashes như audit cũ; val2014 chứa restval TRAIN, không đồng nghĩa Karpathy VALID. Không gọi câu bị cờ là nhãn sai thị giác đã xác nhận. CHAIR chỉ xét từ vựng80 lớp.

## Cặp và thống kê

- Giữ beam gốc, loại câu trùng theo chuẩn hóa khoảng trắng trước tạo cặp; câu rỗng không hợp lệ. Chosen không cờ, rejected có cờ, cùng ảnh. Không trộn cặp chỉ thấp CIDEr vào cặp đối tượng.
- Cặp chính: delta CIDEr_raw >=0.10 (=10 thang x100), abs(lengthC-lengthR)/max(lengthC,lengthR)<=0.30.
- Lưu tất cả cặp đạt, nhưng đơn vị quy mô là ảnh duy nhất. Mỗi ảnh chọn đại diện: chosen CIDEr cao nhất, rồi rejected CIDEr cao nhất, rồi beam rank nhỏ nhất. Không thay luật theo số cặp thu được.
- Funnel distinct/mixed/CIDEr/length; cả pool5 và top1 riêng, duplicate rate, score gaps/signed length gaps, supported object counts/zero-recognized fraction, cờ theo lớp; tách train/restval và số instance trong ảnh (0–2,3–5,6+). Không so trực tiếp pool5 TRAIN với top1 TEST.
- Wilson95% CI cho tỷ lệ ảnh có cặp; ngoại suy quy mô113287 chỉ là ước tính, không cam kết dữ liệu sẽ có đúng số đó. Cặp trong cùng ảnh tương quan; không dùng raw pair count làm cỡ mẫu độc lập.

## Kiểm thủ công và đi/dừng

- Lấy ngẫu nhiên200 ảnh từ ảnh có cặp hợp lệ, một cặp/ảnh; nếu thiếu lấy hết và báo chưa đủ cỡ mẫu. Không phân tầng lớp cho ngưỡng chính. Hoán A/B, ẩn source/điểm/cờ; ảnh nhúng offline. Trả lời A/B/tương đương/không đủ bằng chứng + ghi chú. Nhãn người chấm chưa có cho đến khi thực sự được chấm; không tự điền.
- Người thứ hai chấm độc lập50 ảnh đã khóa, trước đối chiếu. Báo tỷ lệ khớp và kappa khi có nhãn; không coi thiếu nhãn là0% hoặc đã đạt.
- Gate kỹ thuật thực dụng, không phải tiêu chuẩn DPO: >=500 ảnh có cặp/5000; >=90% chiều ưu tiên khớp trong toàn200 (không bỏ tie/unclear khỏi mẫu số); <=5% đảo chiều. Báo Wilson CI và số tie/unclear. Độ dài/số đối tượng/generic caption là kiểm tra shortcut cần review, không tự động kết luận đạt vì từng cặp đã dưới30%.
- Máy chỉ báo gate quy mô và trạng thái CHỜ KIỂM THỦ CÔNG; không tự quyết định train. Nếu thiếu, xem funnel trước; sampling cùng checkpoint là bước brainstorm sau. Không tự checkpoint sớm/fold/tăng mẫu/đổi ngưỡng.

## Sản phẩm và giới hạn

Notebook tự chứa <1MB, source manifest/checks, IDs+lock, JSONL ứng viên/điểm/cặp, thống kê JSON+Markdown, phiếu CSV và HTML A/B offline với khóa riêng, danh sách second-rater50. Giữ mọi output/log/partial khi lỗi; không tự restart. Wall cap4h là giới hạn phiên, không ETA/billing; có tiến trình30s. Có thể chấm lại CPU từ toàn output đã lưu mà không inference lại.

Không dùng TEST để train/tạo cặp. Shared COCO ontology có nguy cơ tối ưu theo thước đo, không tự nó là rò split. Đánh giá ảnh thủ công bổ sung cần thiết; CLIPScore chỉ phụ trợ, POPE không phải phép đo cắm trực tiếp cho captioner này.
