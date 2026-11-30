# Kiểm tra prompt–vùng TRAIN, 30/11/2026

**CPU audit hoàn tất; nhãn xem ảnh hiện là bản đề xuất của trợ lý, chờ người dùng kiểm lại.** Kết quả chưa đủ để kết luận prompt sai là nút thắt chính hoặc huấn luyện bộ lọc tương thích. Không tự chuyển các cặp thiếu hỗ trợ annotation thành nhãn âm.

## Nguồn và phạm vi

- Native prompt cache v175: `ducanh2403/csa-prompt-full-karpathy-v175`, giữ nguyên prompt, UPT boxes và YOLO ROI mà M3 thực sự dùng. Không tạo prompt hoặc detector mới.
- 200 ảnh chọn theo SHA256 seed20261130 từ Karpathy TRAIN/restval, gồm 158 TRAIN + 42 restval. Chọn ảnh trước khi xét có prompt hay không.
- ZIP `native_prompt_region_train_audit_v1_review.zip`, SHA256 `b1ba5dcd093ab68d5a20689972d2f87c5ae0bf0d71b23ae0a36dc968f92633a1`; 83 thành viên. Save Version và notebook của lượt CPU đang chờ người dùng xác nhận.
- Official COCO noncrowd GT, so cùng lớp với IoU ≥0,5 cho **box UPT và vùng YOLO được pooling riêng biệt**. Đây là hỗ trợ từ annotation, không phải ground truth cho hành động hoặc bằng chứng vật không tồn tại.

## Kết quả metadata

| Đối chiếu 598 slot đối tượng | Số slot |
|---|---:|
| Cả UPT và pooled ROI được hỗ trợ | 546 |
| Chỉ UPT được hỗ trợ | 6 |
| Chỉ pooled ROI được hỗ trợ | 7 |
| Cả hai chưa được hỗ trợ | 39 |

Cả hai box được hỗ trợ ở 91,30% slot. Riêng pooled ROI được hỗ trợ ở 553/598 (92,47%). **52 slot không được cả hai cùng xác nhận không đồng nghĩa 52 lỗi**: box nhóm vật, che khuất, vật nhỏ và khác quy ước phạm vi GT có thể làm IoU thấp. Có một cặp khớp hai GT instance khác nhau theo tiêu chí duy nhất; chưa xác nhận đây là lỗi ghép thực thể bằng mắt.

200 ảnh có 598 object slot và 101 relation slot. 8 ảnh không có object prompt; 147 ảnh không có relation prompt, tức 53/200 ảnh có ít nhất một quan hệ. Đây là mức bao phủ của mẫu, chưa phải tỷ lệ trên toàn TRAIN hoặc nguyên nhân được xác nhận của kết quả caption.

## Xem ảnh: bản nhãn đề xuất

Đã xem 70 cặp trên 18 contact sheet và phóng to thêm 12 trường hợp. Các ảnh phóng to chỉ dùng pixel có sẵn. 50 object case được lấy phân tầng, ưu tiên các nhóm khó; 20 relation case lấy tối đa một quan hệ mỗi ảnh. **Không lấy tỷ lệ từ bộ xem ảnh này làm error rate toàn TRAIN.** Nhãn có hỗ trợ annotation, không chấm mù, chưa có người chấm độc lập.

| Bản đề xuất | Có bằng chứng phù hợp | Nghi sai lớp | Chưa rõ |
|---|---:|---:|---:|
| 50 object case | 42 | 3 | 5 |
| 20 relation case | 16 | 0 | 4 |

Ba object case được gắn nhãn đề xuất `wrong_label`:

- **#40 / COCO 55514:** prompt `a snowboard`, nhưng vùng có hai thanh skis hẹp, nhãn Fischer; annotation cũng hỗ trợ skis.
- **#46 / COCO 413141:** prompt `a laptop`, vùng có thiết bị HP dạng phẳng giống máy quét/peripheral. Độ chắc chắn vừa; ưu tiên người dùng xác nhận trước khi coi là lỗi.
- **#50 / COCO 141166:** prompt `an apple`, quả tím sẫm có vẻ là mận. Đây vẫn là nhận định từ ảnh, chưa phải nhãn người dùng.

Một số IoU thấp vẫn hợp lý khi xem ảnh: ROI phủ cả nhóm cà rốt (#21), cả cupcake (#30), phần tay của người (#19/#26), hoặc người ở xa/che khuất. Không tự gán các ví dụ này thành negative.

Bốn relation case giữ `ambiguous`: #56 người cầm đồ ăn có annotation hotdog/sandwich gần như cùng box; #60 người bên bánh chưa thấy rõ đang thổi; #62 chưa phân biệt đang trên tàu hay ở sân ga; #66 bóng và tay bị che một phần. 16 case còn lại có bằng chứng hình ảnh phù hợp với cặp/quan hệ, **không phải độ chính xác quan hệ đã được xác nhận trên phân phối TRAIN**.

Nhãn đầy đủ: [VISUAL_DRAFT_LABELS.json](VISUAL_DRAFT_LABELS.json). Trang ảnh offline có nhãn đề xuất được giao tại Downloads: `native_prompt_region_train_review_codex_draft.html`; JSON: `native_prompt_region_train_labels_codex_draft.json`. Hai file riêng, không ghi đè nhãn gốc trong ZIP. Người dùng có thể sửa nhãn và tải JSON từ trang này.

## Diễn giải và khuyến nghị

Lỗi tên/lớp có xuất hiện, nhưng dữ liệu hiện tại **không ủng hộ giả định đầu vào prompt bị sai hàng loạt**. Một bộ lọc học từ absence/IoU thấp sẽ nhận nhiều nhãn âm không đáng tin. Chưa triển khai hoặc mở train cơ chế đó.

Ưu tiên kiểm lại các nhãn đề xuất, nhất là ba trường hợp sai lớp và những trường hợp chưa rõ. Nếu tiếp tục phát triển phương pháp, cần chốt câu hỏi riêng về cách decoder khai thác các prompt đúng; audit này chưa đo sự sử dụng prompt, chưa chỉ ra nguyên nhân lỗi caption và chưa chứng minh cơ chế mới tăng CIDEr/giảm CHAIR. Không mở thử nghiệm mô hình tiếp theo chỉ từ ZIP này.

## Kiểm tra đã thực hiện và giới hạn

[audit_run1.py](audit_run1.py) có **329 kiểm tra metadata/geometry/text/image PASS**: 6 source SHA của notebook khớp, 598 object +101 relation record tái tính đúng từ filtered GT/native records, cohort/order/hash và 70 case tái tạo đúng, 61 JPEG +70 embedded image hashes khớp, nhãn gốc trống và draft có nguồn rõ ràng. Byte source trong ZIP kiểm nguyên dạng; source local được chuẩn hóa LF để xử lý checkout CRLF của JSON/Markdown. Trang offline đã mở bằng browser: đủ 70 canvas/select, 58 `correct` +9 `ambiguous` +3 `wrong_label`, banner nhãn nháp hiển thị; ảnh đầu render được.

Whole native/annotation files và ảnh gốc không nằm trong review ZIP; SHA nguồn đầy đủ và tư cách TRAIN được kiểm bằng runtime receipts/source locks, không tự rehash các file nguồn đầy đủ tại local. Thumbnail thực tế và ảnh nhúng đã kiểm byte độc lập. CPU worker báo 81,97 giây, không phải thời gian toàn bộ chấm ảnh hoặc thời gian train. Không chạy Torch/model/scorer/Kaggle local; không train, không dùng VALID/TEST, không sửa báo cáo Word/LaTeX.

Đã ghi Sheet `Kết quả mới!A544:E559`, đọc lại đúng 80 ô và kiểm tra bố cục trên Google Sheets; chỉ gộp A:B trong bảng mới để nhãn không bị cắt.
