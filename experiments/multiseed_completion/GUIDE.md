# Gói CE nhiều seed và Baseline SCST seed43

## Bắt đầu ngay: chạy ba notebook đồng thời trên ba tài khoản

| Tài khoản | Notebook chạy đầu |
|---|---|
| 1 | BASELINE_CE_SEED43_RUN1_2GPU.ipynb |
| 2 | M2_CE_SEED43_RUN1_2GPU.ipynb |
| 3 | M2_CE_SEED44_RUN1_2GPU.ipynb |

Import notebook local. Chọn GPU T4×2, Internet ON, rồi Save & Run All. Các file mới chưa được chạy trên Kaggle; static PASS không phải GPU PASS.

## Dataset cần gắn

Baseline CE chỉ hai Dataset:
- `/kaggle/input/datasets/ducanh2403/visual-cache`
- `/kaggle/input/datasets/vuthetam/mscoco-2014` (file dataset_coco.json)

M2 CE thêm:
- `/kaggle/input/datasets/ducanh2403/csa-semantic-banks-v130`

Baseline SCST thêm vào hai Dataset của baseline:
- `/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1`

Không cần prompt-cache175/UPT/YOLO cho hai cấu hình này. Cả ba tài khoản phải truy cập được các Dataset dùng tương ứng. Cache visual B16 đã có; giữ đọc H5 trực tiếp, không chạy encoder hoặc chép lại full patch cache.

## Tài khoản1 sau khi CE seed43 xong

1. Gửi reviewZIP và số SaveVersion để kiểm tra nguồn/checkpoint mới.
2. Dùng BASELINE_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb. Trong cell cấu hình điền `SOURCE_VERSION='owner/notebook/version_CE43'`, bật Kaggle Secret `codex` hoặc `KAGGLE_API_TOKEN`. Không gõ tên Secret thành biến Python, không gửi token vào chat. Không dùng sourcev188 seed42.
3. Nếu không dùng API, gắn WHOLE output CE43 và điền CHECKPOINT_ROOT tới folder chứa identity.json/progress.json/best.bin/checkpoint.bin/receipts; không chỉ file best.bin. Để SOURCE_VERSION trống được trong chế độ gắn folder, nguồn khóa bằng SHA/metadata.
4. SCST kiểm hoàn tấtCE10, seed43, sourceSHA và best theo maxCIDErVALID; không giả định bestepoch9. Huấn luyện2epochSCST rồi đánh giáVALIDhaiendpoint vàTESTendpoint2 giốngrecipebaselineSCST cũ; chưa rerank.
5. Sau đó chạy BASELINE_CE_SEED44_RUN1_2GPU.ipynb.

## Tài khoản2/3: M2 sẽ cần resume có chủ đích

Log cũ M2CE10 khoảng13giờ15phút worker; dự trù14–16giờ gồm dự phòng. RUN1 đặt cap10,5giờ; không nói đây là lượt đủ10epoch. Khi dừng giữ TOÀN BỘ Output và reviewZIP, không restart từ đầu.

Import M2_CE_SEED43_RESUME_2GPU hoặc M2_CE_SEED44_RESUME_2GPU đúng seed. Điền SOURCE_VERSION bằng owner/notebook/version_RUN1 đã kết thúc và bật Secret nhưtrên. Không gắn Output cũng được vì API tải đúng version. Hoặc gắn wholeOutput và điền RESUME_ROOT. Resume cap8giờ, giữoptimizer/RNG/cursor/best/history; không reset scheduler, không tự đổi seed. Nếu nguồn sai/thiếu/hỏng, dừng thay vì trainfresh.

Baseline cũng có RESUME tương ứng để dự phòng, không cần chạy nếu RUN1đủ10epoch. Khi phải resume tiếp nhiều lần, lấy đúng Output của lượt vừa rồi, không quay lại versionđầu. API có thể phải dùng token của chủ nguồn nếu notebookprivate.

## Cấu hình giữ nguyên

CLIPViT-B/16 cached; paralleldecoder3lớp/dropout0,2; FP32/AccelerateDDP2GPU/global32/percaption; CE10/177110updates;113287TRAIN; không sharing/AMP/đổioptimizer/LR. Chỉseed43/44; best=maxVALIDCIDEr,tieearliest. Cùngmodelclasses/math, chỉ guardseed được mở42/43/44 và thêm nguồn/resume metadata.

SCSTbaseline43 dùng internal4342 nhưFull43, 2epoch/7082updates, beam5/max20, rewardbaseline mean5beamCIDEr, CEweight0; nguồn bắt đầu từ baselineCE43best. Không có kết quả train/VALID/TEST mới ở gói chuẩn bị này.

## Thời gian và đầu ra

- BaselineCE mỗiseed dự trù6–7giờ, cap9giờ.
- BaselineSCST2 dự trù6–7giờ, cap10giờ bao gồm chấmđiểm.
- M2CE mỗiseed dự trù14–16giờ, chủ động2phiên; cap không phảiETA, quota đo hay cam kết giới hạn phiênKaggle.
- Tổng account1 khoảng18–21giờ; account2/3 khoảng14–16giờ nếu chạy nối tiếp thuận lợi. Thêm thời gian chuyểnphiên/chấmCPU nếu cần.

Giữ toàn bộ Output (trọng số không nằm trong reviewZIP). File *_review.zip và log cuối in đường dẫn cụ thể. CEchỉchấmVALID nhưlượt cũ; chấmTESTCE sẽ khóaSHAactual sau khi nhậnreview, không điền nhầmVALID vào bảngTEST hoặc chọnseed tốt nhất. Mean±SD dùng đủseed42/43/44 theo cùngquytắc.

Đã kiểm9stdlib/staticfixtures, payloadSHA/cellcompile và9notebooks<1MB. Chưa kiểmCUDA/DDP/model/scorer tại runtime; người dùng tự chạy. Các versiontươnglai đểtrống, không tự đoán/latest. Không tự sửa bảnthảo.
