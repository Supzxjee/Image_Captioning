# FLOPs theo thành phần và thời gian YOLOv8m

Dùng M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb trong Downloads. Kaggle T4 x2, Internet ON. Phép đo dùng GPU0 duy nhất để có latency trên một T4, không DDP.

Gắn duy nhất Dataset vuthetam/mscoco-2014, có dataset_coco.json và JPEG. Bật Secret codex hoặc KAGGLE_API_TOKEN có quyền đọc ducanh2403/2-vi-cai-kia-qua-nhieu/245. CHECKPOINT_ROOT trống tải exact best.bin epoch9, seed42, SHA3fe31a92…; có thể điền đúng file/root mounted. Không cần visual-cache, cache prompt, detectioncache hay checkpointbaseline.

Nếu còn file yolov8m.pt gốc đã tạo detectioncache, điền vào YOLO_PATH. Để trống sẽ tải official YOLOv8m COCO, ghi SHA và số tham số thực tế. Do chưa biết SHA của trọng số gốc tạo cache, kết quả này được ghi là benchmark cùng variant, không xác nhận cùng byte weights.

Các hàng kết quả:
- baseline_captioner: đúng kiến trúc29.553424M, trọng số khởi tạo. FLOPs phụ thuộc hình dạng phép toán. Không chấm chất lượng câu baseline trong lượt này.
- m2_captioner: nạp strict checkpointCE245,49.239288M.
- clip_vision: ảnh1x3x224x224, gồm visualprojection.
- clip_text_M1: một prompt77token, gồm textprojection. Chỉ tính cho xâybank, không nhân vào mỗiảnhcaption.
- clip_rerank: một ảnh và năm câu77token, cùng trọng số CLIP đã dùng, không cộng trùng tham số.
- yolov8m_forward: forward640squareFP32, fusedinference, ghi params unfused/fused.
- yolov8m_predict:100TESTảnhseed42 ×3lượt, batch1/conf.5/iou.7/rectFalse/max_det300, mean/median/p95. Timer gồmletterbox/H2D/forward/NMS/API overhead, không đọc/giải mãfile JPEG hoặc nạpmodel.

Captioner encode1lần +20forward full-prefix của5beam, khôngKVcache/EOSearlystop. Thực hiện đúng khối lượng neural forward tối đa của beamsearch hiện có, không tínhNLL/topk/chấmcâu. Prefix tổnghợp và inputzeros để cố định shapes, không phải caption đã sinh. Timer30repeats/warmup10, CUDA sync, FP32/noTF32, residenttensors. Đây là max-lengthneural latency, khác workerwall2GPU trong bảng cũ.

FLOPs dùng Torch FlopCounterMode, FMA=2. Calibrate bằng matmul và Conv2d trước khi báo số. Lưu *_counted_ops.json; kết quả gồm các toán tử có công thức. Không tuyên bố đếm đủsoftmax/LayerNorm/activation/lookup/topk/NMS/preprocessing/data movement. Các cột trong bài phải giữ chú thích quy ước này.

Output /kaggle/working/m2_component_cost_run1, result.json và cost_table.csv. Giữ *_counted_ops.json, calibration.json, cost_protocol.json, yolo_weights.json, clip_assets.json, yolo_latency_samples.json và yolo_image_subset.json. Nếu lỗi, partial_costs.json giữ thành phần đã hoàn tất, không sửa dữ liệu để ép complete. Gửi m2_component_cost_run1_review.zip; giữ toàn bộ Output.

WALL_HOURS=2 là giới hạn dừng toàn lượt, không phải ETA. Notebook không cài lại Torch/NumPy. Đã kiểm tra static/stdmock, chưa chạy Torch/model/profiler local. Chỉ người dùng chạy notebook theo AGENTS.md.
