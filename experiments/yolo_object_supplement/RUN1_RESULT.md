# Bổ sung đối tượng YOLO khi suy luận — VALID1000, v208

**Lượt chạy hoàn tất, nhưng không đạt tiêu chí tiếp tục đã khóa. Giữ mô hình/prompt gốc v202; không mở TEST, tăng slot hoặc train lớn tự động từ kết quả này.** Bổ sung thông tin làm đổi điểm decoder nhưng chưa đem lại lợi ích caption tổng thể được chứng minh.

Người dùng báo output **Save Version208**, chưa cung cấp riêng owner/slug của notebook chạy. Nguồn trọng số xác nhận độc lập vẫn là `ducanh3/notebook7bc83c4c76/202`, export SHA `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`. File log notebook trong `input_source/` là log tải từ nguồn202, không dùng làm bằng chứng owner của output208.

## Cấu hình đã kiểm

- Cùng1000VALID đã khóa,53,183,736tham số/FP32/eval/beam5/max20, hai GPU T4 mỗiGPU một nhánh suy luận độc lập. Không DDP, optimizer, train, TEST hoặc rerank.
- Native giữ nguyên. Candidate thêm tối đa2lớp YOLO chưa có với confidence≥0,70, loại box gần trùng IoU≥0,80, chỉ dùng slot trống/tổngcap8; mọi slot cũ và quan hệ UPT giữ nguyên. Tái dùng embedding175, không CLIP encoding mới, không dùng GT/reference chọn slot.
- Đã thêm **301slot vào232ảnh**.768ảnh không đổi input; tất cả có caption, token tới EOS và điểm decoder giống hệt giữa hai nhánh.19record chỉ khác số PAD=0 sauEOS theo độ dài batch, không thay câu hay điểm.
- Native1000caption tái hiện đúng toàn bộ caption v202 đã lưu từ pilot trước. Hai model tensor hashes và first-batch patch hashes bằng nhau; freeze/count/lineage/preflight guards PASS.

## Điểm số

Quality scores nhân100; CHAIR/Recall là phần trăm. Cùng reference subset/IDF1000, **không so trực tiếp điểm CIDEr này với TEST5000**.

| Thang đo | Native v202 | Thêm YOLO | Chênh lệch |
|---|---:|---:|---:|
| BLEU-1 | 81,90 | 81,78 | −0,11 |
| BLEU-4 | 40,39 | 40,50 | +0,11 |
| ROUGE-L | 59,84 | 59,77 | −0,08 |
| CIDEr | 134,76 | 134,57 | **−0,19** |
| CHAIRs (%) | 5,70 | 5,60 | −0,10đpt |
| CHAIRi (%) | 3,7688 | 3,6386 | −0,1302đpt |
| Object Recall (%) | 46,4052 | 46,4986 | +0,0934đpt |
| Từ/caption | 8,804 | 8,804 | 0 |

METEOR/SPICE không chạy theo phạm vi pilot đã khóa, không điền bằng số suy đoán.

- CIDEr delta chính xác −0,1936điểm; paired10000-bootstrap95%CI **[−0,6238; +0,1843]**. Chưa chứng minh cải thiện, tương đương hoặc gây hại.
- CHAIRs57→56caption bị gắn cờ, **1hết cờ/0caption cờ mới**; delta−0,10đpt,95%CI[−0,30;0]. Chỉ một sự kiện, không đủ để khẳng định giảm hallucination ổn định.
- Hallucinated mentions60→58, tổng object mentions1592→1594; CHAIRi giảm không chỉ do mẫu số. Recalled unique1491→1494/cùng3213.
- Gate tăng≥0,5CIDErpoint FAIL. Các điều kiện không tăng số caption cờ, giữ≥95%độ dài, có bổ sung thật và caption ảnh không đổi input phải trùng đều PASS; **joint gate FAIL**. Không dùng các điểm tăng riêng lẻ để đảo quyết định sau khi xem kết quả.

## Thông tin bổ sung đã tác động thế nào?

Trong232ảnh có input mới, **26caption đổi (11,21%)**,206caption không đổi. Trên26câu đổi,13tăng CIDEr/13giảm; mức giảm lớn hơn tổng mức tăng. CIDEr trung bình riêng232ảnh giảm0,8347điểm; đây là mô tả subset đã bị can thiệp, không thay kết quả chính1000ảnh.

Điểm decoder của **cả206câu không đổi nhưng có thêm slot** đều thay đổi trên1e−6, trong khi768input gốc giữ điểm y hệt. Vì vậy không thể kết luận decoder/M3 hoàn toàn bỏ qua prompt. Bằng chứng phù hợp hơn là can thiệp có làm đổi phân phối điểm nhưng hiếm khi đổi câu đứng đầu và chưa tạo lợi ích ròng. Chưa đo attention quality, logits đầy đủ, hoặc nguyên nhân cơ chế thất bại.

Theo ánh xạ lớp của CHAIR, trong301slot thêm,43lớp đã được caption native nhắc tới dù không có trong native object prompt; sau bổ sung là48. Có6lượt nhắc mới/1lượt mất. **Thiếu lớp trong prompt không đồng nghĩa mô hình chưa nhận biết lớp đó**, vì còn visual memory và bank alignment. Đây là parser-based mention diagnostic, không phải grounding accuracy.

Các lớp thêm nhiều nhất: car36,chair34,bottle33,cup30. Chính sách ưu tiên confidence detector, chưa học mức hữu ích của slot đối với caption; việc này có thể gây dư thừa/nhiễu nhưng **chưa được xác nhận là nguyên nhân** bằng audit ảnh hoặc đối chứng khác.

## Ví dụ từ caption và scorer, chưa xem ảnh mới

| COCO / slot thêm | Native | Candidate | Quan sát |
|---|---|---|---|
| 518188 / dog | a window with a cat looking out of it | two dogs looking out a window of a window | cat bị CHAIR gắn cờ được bỏ, dog không bị cờ; CIDEr+6,63điểm cho ảnh. Câu mới có lặp từ; chưa human-verify nội dung/số lượng. |
| 163831 / cell phone | a cat sitting on a bed with a cell phone | a cat sitting on a bed next to a bag | Thêm slot cell phone nhưng caption bỏ cell phone; CIDEr−70,28điểm cho ảnh. Không có quy luật thêm slot thì phải nhắc đúng từ đó. |
| 382758 / microwave | a toaster oven sitting on top of a table | a microwave sitting on top of a table | CHAIR gắn cờ toaster/oven trước đó và microwave sau đó. Số caption cờ không tăng, nhưng có thay một tên đối tượng bị cờ bằng tên khác. |

Danh sách đủ26cặp: [RUN1_CHANGED_CAPTIONS.json](RUN1_CHANGED_CAPTIONS.json). Không đồng nhất CIDEr tăng với caption đúng: ví dụ COCO356570 tăng79,20điểm nhưng câu mới kết thúc ở “on”. CHAIR chỉ kiểm các lớp đối tượng COCO, không xác minh hành động, quan hệ, thuộc tính hay mức đầy đủ của câu.

## Quyết định và giới hạn

**Dừng mở rộng chính sách bổ sung thẳng ở inference này; giữ v202 gốc.** Không có cơ sở train full chỉ vì audit nguồn cho thấy YOLO có độ bao phủ cao hơn. Thử nghiệm chưa cho model học với phân phối slot mới, nên cũng chưa bác bỏ retraining với YOLO hay mọi cơ chế khai thác thông tin bổ sung. Nếu tiếp tục nghiên cứu, cần một quyết định riêng cho phương pháp/lịch học/đối chứng; không tự nối thêm run sau ZIP này.

[audit_run1.py](audit_run1.py): **4161kiểm tra metadata/text/NumPy PASS**.74ZIPfiles đọc một lần/cache,34sourceSHA đúng; replay1000selection/old-slot+relation preservation; **7candidate-arraySHA không chứa text-ID** tái tạo đúng từ box/geometry; CIDErmeans,CHAIRintegers/ratios,cohort/refs/captions,10000pairedbootstrap và gate khớp. Binary checkpoint/vector/cache arrays không có trong ZIP; full-data/model tensor identities là runtime receipts. Original410dictionary và text-ID array SHA chưa rehash độc lập; policy replay dùng toàn bộ noun được yêu cầu, phù hợp với missing-embedding counter=0 trong receipt. Không chạy model/Torch/officialscorer/Kaggle local.

Một model, reusedVALID1000, inference-only, confidence/cap cố định và không ảnh mới để human-review. Worker inference hai nhánh123,68/123,60giây chạy song song; không phải thời gian toàn notebook/chi phí quota. Không sửa báo cáo Word/LaTeX.

Đã ghi Sheet `Kết quả mới!A593:E612`, đọc lại đúng100ô và cập nhật READY→COMPLETE. Đã kiểm format metadata/mở đúng range; chụp vùng bảng mới thất bại nên chưa xác minh đầy đủ bố cục trực quan.
