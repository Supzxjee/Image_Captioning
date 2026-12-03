# Full B/16 + RCA-ROI — chốt trước triển khai, 02/12/2026

## Quyết định

Người dùng duyệt thử Full + RCA, sau đó chốt **visual B/16**, text B/16, quota 15h. Fresh seed42, CE10 theo Full B16 cũ; không khởi đầu từ SCST/B32, không thêm gate/RL/rerank. Không tự chạy Kaggle hoặc mô hình local. Đây là thích nghi mục tiêu relative contrastive alignment vào nhánh object của M3, không tái lập toàn bộ RCA-NOC (https://arxiv.org/abs/2312.06299).

## Câu hỏi và đối chứng

Mục tiêu phụ gắn ROI–prompt trực tiếp vào Slot MLP có giúp Full cải thiện CIDEr và CHAIR? Đối chứng chính Full B16 CE seed42 cùng kiến trúc/lịch học: VALID CIDEr120.2955, CHAIRs4.00%; TEST chưa dùng để chỉnh RCA. M2, nhánh relation M3, decoder parallel3/dropout.2, FP32/DDP/global32, per-caption, direct H5, 177110 updates và chọn best bằng VALID CIDEr giữ nguyên. Một seed, thêm giám sát annotation TRAIN; không quy gain cho riêng loss nếu chưa đối chứng nguồn annotation.

## Cặp tương đối TRAIN

Chỉ Karpathy TRAIN/restval113287. COCO instances_train2014 và instances_val2014 cần cho restval; lọc ID trước sử dụng, không dùng Karpathy VALID/TEST annotations làm nhãn học. Giữ nguyên native v175 object slots/ROI liên kết với YOLO; annotation không sửa caption path.

Frozen CLIP B16 global image embedding được tái tạo từ raw CLS768 đã cache bằng official post_layernorm và visual_projection. Không chạy lại vision encoder. Text dùng chính vectors512 v175, chỉ các prompt object ánh xạ rõ tới COCO80. Global cosine chỉ xếp hạng, không phải bằng chứng đúng tại ROI. Profile H5 cũ không có revision; giả định tương thích official B16 được ghi rõ, không gọi independently verified. Dừng nếu ranking TRAIN annotation-supported có trung bình margin không dương hoặc không đủ100 cặp; không tự đổi ngưỡng/retry.

Positive là prompt native của slot có cùng lớp với annotation không crowd và IoU(actual roi_bbox, GT)≥0.5. Negative chỉ lấy lớp COCO khác **có annotation trong cùng ảnh**, mọi box/crowd của lớp này chồng ROI<0.1; không dùng 'không được detector thấy' làm âm. Các cặp đồng nghĩa/umbrella categories định sẵn (vehicle/furniture/sports/food) bị loại. Giữ tối đa3 lớp âm/slot, chỉ khi global CLIP positive−negative≥0.01, chọn lớp âm khó nhất theo cosine rồi category ID. Weight=clip(margin/0.1,0.1,1). Lọc này bảo thủ và có thiên lệch teacher; có thể bỏ nhiều slot, phải báo coverage theo lớp và images, không diễn giải là mọi ROI đã được học căn chỉnh.

## Mục tiêu và đường gradient

L=CE+0.05 RCA; RCA = weighted mean softplus((cos(z_roi,z_neg)−cos(z_roi,z_pos))/0.1). Reuse W_roi và W_text là hai phân hoạch512×512 của **first Linear trong object_prompt.slot**, không thêm head/parameters. z_roi=W_roi pooled original Vo, z_text=W_text CLIP prompt. Caption vẫn dùng toàn bộ Slot MLP cũ. Auxiliary forward dùng lại Vo của đúng lần encode CE, không encode ảnh lần hai. Relation branch không đổi. Không gọi score này là probability/ground truth.

DDP objective cộng CE theo số token toàn globalbatch và RCA theo tổng weight toàn globalbatch, kể cả tail16+11 hoặc một rank không có cặp. Không `.module` bypass reducer. Padded/empty pairs góp zero có graph; mọi rank cùng collectives. Validation/inference forward không đọc RCA labels; state_dict/parameter count53,183,736 và output inference giữ nguyên nếu weights như nhau.

## Kiểm tra và ngân sách

Local chỉ AST/closure/hash/NumPy/mock: filtering, padding, exact tail weighting, source parity, no heldout teacher rows. Kaggle đầu lượt kiểm CUDA, ordinary preflight và RCA forward/gradient/lambda0/inference parity, global32/tail27 joint gradients. Static PASS không thay CUDA PASS. Main fresh initialization; preflight không tính vào177110updates.

Cap notebook14h với quota15h là giới hạn chủ động, không ETA hoặc cam kết giới hạn phiên Kaggle. Lưu atomic checkpoint/optimizer/RNG/cursor mỗi500updates và mỗi epoch; nếu platform dừng sớm giữ entire Output và resume đúng arm. Cache cặp nhỏ được lưu trong Output, có thể dùng lại bằng RCA_CACHE_ROOT; không copy full patch cache. Không tự tăng quota, train lại hoặc chấm TEST. Hoàn thành CE mới chấm best/end VALID theo evaluator cũ; kết quả chưa tồn tại.

Tổ chức triển khai: notebook CPU riêng tạo cặp một lần, không cấp GPU và không chạy vision encoder. Gắn Output CPU vào notebook Full như Input; Full không tự tạo lại cache trên GPU. Projection teacher chỉ tải artifact official có SHA đã kiểm từ HF metadata; không cài lại Torch. Native vector table chứa cả TRAIN/VALID strings nhưng danh sách ứng viên bị giới hạn các object prompt thực sự xuất hiện trong TRAIN.

## Amendment phạm vi — 03/12/2026

Người dùng chốt: **RCA dành cho bài báo sau; bài báo hiện tại không sử dụng RCA.** Giữ nguyên lịch sử thiết kế, notebook, cache và kết quả partial đã audit. Không đưa RCA hoặc điểm VALID partial của nó vào kiến trúc, đóng góp hay bảng thực nghiệm chính của bài hiện tại. Bài hiện tại dựa trên Full B16 M1–M2–M3 và các kết quả CE/SCST/rerank/ablation đã có. Việc viết/hoàn thiện bài hiện tại không phụ thuộc chạy nốt RCA; không tự resume từ quyết định này. Đây là thay đổi phạm vi công bố, không phải thay đổi hay kết luận lại kết quả thực nghiệm.
