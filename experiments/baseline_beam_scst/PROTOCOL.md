# Baseline parallel3 + beam SCST — quyết định 30/11/2026

Người dùng đồng ý bổ sung đối chứng baseline + cùng lịch SCST; còn29 giờ GPU. Agent chỉ chuẩn bị notebook local và kiểm tra metadata/static/mock; người dùng tự chạy Kaggle. Không mở cơ chế mới, không train lại CE hoặc sửa báo cáo.

## Câu hỏi và giới hạn

Baseline thị giác có decoder parallel3/dropout0.2, cùng mã decoder với Full. Học tiếp baseline giúp kiểm tra mức chất lượng đạt được khi baseline cũng được tối ưu CIDEr, thay vì so Full+SCST với baseline chỉ CE. Đây là đối chứng cùng recipe, **chưa đồng seed**: baseline CE188 seed42, Full CE179/SCST202 seed43. Không quy chênh lệch sau SCST riêng cho căn chỉnh; khác seed, tổng tham số và checkpoint CE vẫn là giới hạn. Không tự khởi tạo baseline seed43 hay học Full seed42 để lấp chỗ trống này.

## Nguồn và lịch cố định

- Baseline `ducanh3/notebook7bc83c4c76/188`, best CE epoch9, SHA `1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b`,29.553.424 tham số. Tải đúng best.bin qua pinned Kaggle API; optional mounted file phải đúng SHA. Không latest/full-model fallback. Strict checkpoint/source/vocabulary/decoder contracts trước train.
- Hai epoch SCST thuần: mỗi epoch113.287 ảnh TRAIN,3.541 update, tổng7.082; cùng thứ tự sealed cache và tail7, global32/local4×accum4/DDP2GPU/FP32. Không CE, AMP, feature sharing hay clipping. Adam lr4e-6,betas(.9,.99),eps1e-8,weight_decay0; optimizer mới khi CE→SCST, giữ nguyên Adam/RNG/cursor giữa hai epoch và khi resume.
- Beam5/max20/train-mode, reward CIDEr-D TRAIN, baseline trung bình5beam, loss/token denominator20 theo beam_policy đã dùng cho Full. Dùng train_beams_fast đã kiểm tra ở Full epoch2; không đổi thuật toán/weights chọn beam. Policy RNG4242+rank phù hợp seed42; Full dùng4342+rank, ghi rõ khác biệt này.
- Dùng lại cache `ducanh3/csa-scst-full-karpathy-cache-v1` và COCO JSON. Cached semantic metadata vẫn được xác minh bởi bộ đọc gốc nhưng không đưa vào mô hình baseline. Không CLIP/UPT/YOLO inference hay chép full patch cache; patch mmap readonly từ Dataset. Rebind chỉ local VALID model metadata sau khi xác minh cache gốc, không đổi feature/reward/reference bytes.

## Đánh giá và bảo toàn

Lưu epoch1 và epoch2, checkpoint latest atomic mỗi100update và lúc cap, đủ model/Adam/hai-rankRNG/cursor/epoch/source/recipe identity. Preflight6update ở3shard và tail7 bị bỏ; real train khởi đầu lại từ CE, không từ preflight. Hai epoch được định trước, không dừng/chọn theo điểm TEST. VALID5000 top1/basic+CHAIR+NLL cho cả hai endpoint; TEST5000 đủ8metrics cho endpoint2 cố định. Lưu cả5beam, không rerank baseline trong lượt này: so trước rerank với Full epoch2 CIDEr132.5474;132.8530 thuộc Full+rerank và phải trình bày riêng. TEST đã được dùng trong lịch sử phát triển, không gọi untouched test.

Mỗi phase lưu riêng; scorer lỗi giữ caption để recovery CPU, không train/sinh lại tự động. Cap10h wall/phiên gồm setup/eval, không phải ETA hay hứa quota; reserve2h sau train. Giới hạn do người dùng có29h quota, không suy diễn GPU-hours=wall-hours. Thiếu CUDA/quyền API/sai nguồn/OOM/nonfinite phải dừng, không tự reinstall Torch hay đổi recipe. Resume chỉ đúng notebook/recipe/software/cache/source, không tiếp Full hoặc CE cursor.

## Kiểm tra trước giao

Host compile tất cả cell/payload, source closure/SHA, AST model/gradient groups/optimizer/beam/reward contracts; mock checkpoint routing, cache rebind, epoch transitions/resume boundaries/source mismatch, preservation/review packaging. Không import Torch/neural/scorer hoặc tải checkpoint qua API trên máy. CUDA/strict binary load/autograd/DDP/scorer quality chỉ được xác nhận bởi lượt Kaggle của người dùng.
