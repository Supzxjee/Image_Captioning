# Nguồn huấn luyện YOLOv8m và giao ảnh Karpathy TEST

Ngày kiểm tra: 07/12/2026. **YOLOv8m pretrained COCO, không fine-tune lại**, theo xác nhận trực tiếp của người dùng. Tài liệu Ultralytics mô tả trọng số COCO; cấu hình chính thức dùng **train2017 (118.287 ảnh)** để huấn luyện và **val2017 (5.000 ảnh)** để đánh giá. Đây là nguồn huấn luyện chuẩn của checkpoint phát hành sẵn; chưa xác minh SHA file `.pt` thực tế đã tạo cache.

## Kết quả đối chiếu ID

| Tập ảnh detector/COCO | Giao với 5.000 ảnh Karpathy TEST | Tỷ lệ |
|---|---:|---:|
| train2017 — tập huấn luyện chuẩn YOLOv8m | **4.407** | **88,14%** |
| val2017 — tập đánh giá chuẩn detector | **593** | **11,86%** |
| train2014 — chỉ riêng tập train gốc năm 2014 | **0** | **0%** |

Đối chiếu trực tiếp danh sách `train2017.txt` và `val2017.txt` từ gói nhãn do **Ultralytics phát hành**, không chỉ suy từ năm trên tên ảnh. Hai tập rời nhau, hợp lại đúng 123.287 ảnh trong cache. Tất cả ảnh Karpathy TEST của pipeline nằm trong val2014 gốc; việc chia lại dữ liệu năm 2017 đưa 4.407 ảnh trong số đó sang train2017. Bộ ID val2017 còn được kiểm tra khớp với một bản sao `instances_val2017.json` tại Hugging Face, khóa revision cụ thể.

`TEST5000_SPLIT_MEMBERSHIP.csv` ghi từng ID, tên ảnh gốc và cờ thuộc ba tập. `RESULT.json` lưu toàn bộ ID giao, số đếm, SHA các nguồn và 18 kiểm tra PASS.

## Truy nguồn đúng cache đang dùng

- Dataset công khai `ducanh2403/objectdetectionecache`, version 1, cập nhật 15/09/2026; metadata không có mô tả model hoặc checkpoint.
- Tải đúng `objectdetectioncache.json`: 80.889.164 byte, SHA256 `498825daf8f8773a1c92f4111dc4ccf1f4296343f952b486e0aa56caf82ec04c`, khớp SHA trong `csa_per_caption_rerank_data.py` và `coverage_data.py`.
- 123.287 mục ảnh, gồm 82.783 train2014 và 40.504 val2014. Từng mục chỉ có `objects`; từng detection chỉ có `label`, `bbox`, `conf`. **JSON không chứa tên, SHA checkpoint, phiên bản thư viện, cấu hình hay nhật ký huấn luyện.** Không suy phiên bản model từ các detection.
- Model YOLOv8m và việc không fine-tune được xác định từ người dùng, ghi riêng tại `DETECTOR_PROVENANCE.json`. Chưa có notebook tạo cache hoặc file trọng số thực tế để xác minh độc lập.
- Dùng đúng 5.000 ID đã khóa trong output Full v202; khớp bộ TEST lịch sử của baseline. SHA chuẩn hóa danh sách ID: `18a173e42d695050f9700423634f3caee4401a03ba9481320f57044806a8bc95`.

## Ý nghĩa đối với kết luận nghiên cứu

Có giao ảnh giữa tập huấn luyện detector chuẩn và tập đánh giá caption. Không nên mô tả toàn bộ hệ thống là chưa từng tiếp xúc Karpathy TEST: thông tin thị giác/nhãn hộp của phần lớn ảnh có thể đã được học ở giai đoạn tiền huấn luyện detector. Việc đóng băng detector không xóa lịch sử huấn luyện đó; ảnh hưởng có thể đi qua box ở M3 và tín hiệu nhất quán đối tượng trong rerank.

Đây **không tự chứng minh decoder đã được học bằng caption tham chiếu TEST**, cũng không cho biết mức tăng CIDEr hoặc giảm CHAIR do giao ảnh là bao nhiêu. 593 ảnh còn lại thuộc val2017 của detector, nên cũng không nên gọi là tập kiểm tra hoàn toàn chưa dùng: chúng có thể tham gia chọn/đánh giá checkpoint detector, dù không nằm trong tập cập nhật gradient chuẩn. Số đếm không chứng minh mỗi ảnh thực tế xuất hiện trong mọi epoch hoặc mọi augmentation.

Các đối chứng cùng dùng detector/cache giữ cố định nguồn tiền huấn luyện này, nhưng không chứng minh tính khái quát sang ảnh mới đối với toàn hệ thống. So baseline không dùng detector với Full có detector còn khác về nguồn giám sát ngoài nhánh caption, nên không quy toàn bộ chênh lệch cho riêng cơ chế M3.

### Cách ghi phần giới hạn được đề xuất

> Bộ phát hiện đối tượng sử dụng trọng số YOLOv8m tiền huấn luyện trên COCO train2017 và không được huấn luyện lại trong nghiên cứu này. Đối chiếu ID ảnh cho thấy 4.407 trong 5.000 ảnh Karpathy TEST (88,14%) thuộc tập train2017 của bộ phát hiện; 593 ảnh còn lại thuộc val2017. Vì vậy, tập TEST được tách khỏi dữ liệu huấn luyện mô hình sinh chú thích nhưng không độc lập hoàn toàn với dữ liệu tiền huấn luyện của bộ phát hiện. Kết quả cần được diễn giải trong điều kiện sử dụng detector tiền huấn luyện; nghiên cứu hiện tại chưa định lượng riêng ảnh hưởng của sự giao ảnh này.

Đoạn trên dựa trên xác nhận của người dùng về trọng số phát hành sẵn và nguồn chính thức, không phải kiểm tra SHA file checkpoint thực tế. Chưa sửa bản thảo. Khuyến nghị giữ kết quả hiện có và công bố rõ điều kiện này; một detector chỉ học trên Karpathy TRAIN hoặc đánh giá trên dữ liệu độc lập là hướng kiểm tra bổ sung, chưa được chuẩn bị/chạy trong lượt này.

## Nguồn và giới hạn kiểm tra

- [YOLOv8 chính thức](https://docs.ultralytics.com/models/yolov8/).
- [Cấu hình COCO chính thức](https://github.com/ultralytics/ultralytics/blob/main/ultralytics/cfg/datasets/coco.yaml).
- [Gói danh sách/nhãn COCO 2017 do Ultralytics phát hành](https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip).
- [Dataset detection thực tế](https://www.kaggle.com/datasets/ducanh2403/objectdetectionecache).
- [Bản sao annotation dùng kiểm tra chéo val2017, khóa revision](https://huggingface.co/datasets/merve/coco/blob/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json).

Chỉ kiểm tra metadata, cấu trúc JSON, nguồn văn bản, SHA và phép toán tập hợp ID bằng Python chuẩn. Không chạy YOLO, Torch, inference, notebook Kaggle, scorer hoặc huấn luyện mới. Các gói tải về chỉ dùng danh sách ảnh/nhãn, không tải ảnh. Dữ liệu nguồn lớn được giữ local và bỏ qua Git; kết quả có thể tái kiểm tra từ SHA và danh sách công khai.
