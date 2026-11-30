# Độ bao phủ đối tượng trong prompt — 30/11/2026

**CPU audit hoàn tất. Đã xác nhận phần đầu vào prompt còn thiếu lớp đối tượng mà YOLO có thông tin hỗ trợ. Chưa xác nhận bổ sung chúng sẽ tăng chất lượng caption.** Kết quả này ưu tiên kiểm tra nguồn prompt trước khi sửa kiến trúc M3; không mở train hoặc bổ sung prompt tự động.

## Phạm vi và nguồn

Giữ đúng 200 ảnh Karpathy TRAIN/restval của audit trước, cùng native175 và official GT. Không chọn lại mẫu theo kết quả. ZIP `native_prompt_object_coverage_v1_review.zip`, SHA256 `385169e29316ac21c00506e20d46f2193a53db79d65132ca1d2e1e3ec57227d6`, 31 file. Số Save Version/notebook của output đang chờ người dùng xác nhận.

- Cache UPT: nguồn SHA24e7861a…, **đã qua lựa chọn trước khi lưu**, không phải raw output của mạng UPT.
- Cache YOLO: nguồn SHA498825da…, dựng lại đúng top150/order/FP32 clip của ROI cache cũ.
- Prompt cuối: exact native175, 598 object slot; replay đầy đủ matching/collision/cap và các quan hệ khớp.
- Caption TRAIN chỉ dùng dò tên lớp qua từ điển COCO/plural/person và alias đã khóa. Không đưa caption/GT vào input prompt, không thay box hay huấn luyện.

## Độ bao phủ lớp và thực thể

Một **cặp ảnh–lớp** là một lớp trong một ảnh, bất kể có bao nhiêu vật cùng lớp. Có 575 cặp có valid noncrowd GT, trong đó 335 cặp cũng được từ điển nhận ra trong ít nhất một caption TRAIN. Tên lớp hiện diện chưa đảm bảo đúng vị trí.

| Phép đo trên cùng200ảnh | Cache UPT đã chọn | YOLO top150 | Prompt cuối M3 |
|---|---:|---:|---:|
| Lớp có tên trong nguồn /575 cặp GT | 370 (64,35%) | 509 (88,52%) | 346 (60,17%) |
| Lớp có tên /335 cặp caption + GT | 302 (90,15%) | 329 (98,21%) | 295 (88,06%) |
| GT instance khớp một-một /1358 | 618 (45,51%) | 993 (73,12%) | 553 (40,72%) |

Instance matching yêu cầu cùng lớp, IoU≥0,5 và mỗi prediction/GT chỉ được ghép một lần. Không dùng tên lớp hay một box lớn để nhận công cho nhiều GT. Loại 19 crowd annotation. Bảng instance tính **mọi vật GT**, kể cả vật nhỏ hoặc không được caption nhắc; không diễn giải 40,72% thành mức thiếu thông tin bắt buộc cho caption.

Hai audit không mâu thuẫn: audit trước hỏi **slot đã đưa vào có phù hợp không** (546/598 được cả UPT/ROI GT hỗ trợ); audit này hỏi **bao nhiêu lớp/vật có trong GT đã được đưa vào**. Prompt có thể phần lớn đúng nhưng vẫn chưa đầy đủ.

## 40 cặp caption + GT còn thiếu

Prompt cuối thiếu tên lớp ở **40/335 cặp**, thuộc31ảnh:

- **33 cặp đã không có lớp đó trong cache UPT**; không thể giải quyết bằng chỉ bỏ IoU hay tăng cap ở khâu ghép sau đó.
- **7 cặp có trong cache UPT nhưng mất sau ghép**: 5 cặp do IoU<0,5, 2 cặp không có YOLO cùng lớp. Không có cặp nào trong nhóm40 bị mất hoàn toàn tên lớp chỉ vì cap8.
- **31/40 cặp có box YOLO được GT cùng lớp hỗ trợ**, thuộc25ảnh; trong đó27cặp thiếu ngay từ cache UPT. Đây là cơ hội bổ sung theo annotation, chưa phải31prompt chắc đúng hoặc31ảnh cải thiện.
- 9 cặp còn lại không có YOLO GT support theo phép đo; không tự coi là vật vắng mặt hoặc prompt sai.

Các lớp thiếu gồm book5cặp, sink2, oven2, cup2, baseball bat2, bench2, bowl2, chair2, car2 và các lớp khác. Ví dụ: COCO245243 thiếu book/sink trong prompt và UPT cache nhưng YOLO có GT support; COCO449613 có baseball bat trong UPT cache nhưng toàn bộ8candidate bị loại bởi IoU, trong khi YOLO khớp4GTbat. Các ví dụ này là metadata, **chưa xem ảnh mới trong lượt này**. Danh sách40cặp: [RUN1_MISSING_CLASSES.json](RUN1_MISSING_CLASSES.json).

## Mất slot ở đâu?

Toàn bộ cache UPT chọn có828object record trong200ảnh:

| Trạng thái sau replay | Số object record |
|---|---:|
| Giữ trong M3 | 598 |
| Có YOLO cùng lớp nhưng IoU<0,5 | 140 |
| Bị cap8 | 57 |
| Không có YOLO cùng lớp | 33 |

16ảnh chạm cap8. **230 slot bị loại không phải230lỗi hoặc230lớp bị mất.** Có thể nhiều slot cùng lớp; vì vậy dù có57record mất do cap, không cặp nào trong40lớp caption+GT thiếu hoàn toàn là do cap. Không có tie/collision event trong mẫu, không khái quát rằng chúng không bao giờ xảy ra.

## Khuyến nghị

Ưu tiên một phép so sánh có giới hạn giữa prompt hiện tại và prompt được bổ sung **nguồn đối tượng YOLO**, giữ UPT cung cấp quan hệ. Lựa chọn slot bổ sung phải dựa vào dữ liệu inference như confidence, lớp/box và hạn chế trùng lặp; **không dùng GT hoặc caption tham chiếu để chọn slot lúc suy luận**. Không bỏ IoU đồng loạt: phần lớn lớp thiếu ở nhóm40 đã vắng trước khâu này.

Đây mới là đề xuất, chưa triển khai notebook/model run tiếp theo. Những lần can thiệp2ảnh trước không đủ để suy ra lợi ích trên phân phối caption; cũng không nên bỏ qua chúng khi thiết kế kiểm tra mới. Trước khi train lớn cần chốt comparison/budget/cohort và đánh giá caption cùng hallucination. Nếu input đầy đủ hơn mà caption không cải thiện, phải xem khả năng khai thác prompt ở decoder thay vì tiếp tục thêm slot.

## Kiểm tra và giới hạn

[audit_run1.py](audit_run1.py) có **3638 kiểm tra PASS**: 15sourceSHA, exact native200/cohort/GT trùng audit trước, replay200record/trace/lexicon, toàn bộ bảng/per-class/size/count/CSV khớp. Kiểm lại hình học và tính một-một mọi assignment; maximum match count được đối chiếu thêm bằng thuật toán augmenting path chạy từ phía prediction. ZIP đọc một lần, các lần phân tích sau dùng cache.

Full source native/UPT/YOLO/Karpathy/annotation SHA là runtime receipts; selected subsets và phép tính đã tái kiểm độc lập, không tự load toàn bộ input nguồn tại local. Caption được lấy lại từ diagnostic records trong ZIP, chưa đối chiếu full dataset local. Từ điển có thể bỏ sót synonym hoặc nhận nhầm đa nghĩa, không giải quyết caption-to-instance coreference.200TRAIN là diagnostic sample, không phải TEST hay bằng chứng tăng CIDEr/giảm CHAIR. Bbox-size bins không phải official COCO AP size evaluation. WorkerCPU96,56giây; không phải thời gian train hoặc toàn bộ quy trình kiểm tra. Không chạy model/Torch/scorer/Kaggle local; không sửa Word/LaTeX.

Đã cập nhật trạng thái protocol thành COMPLETE và ghi Sheet `Kết quả mới!A568:E584`, đọc lại đúng85ô; kiểm tra trực quan bảng số liệu và diễn giải trên Google Sheets.
