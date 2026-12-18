# M2 sau CE, seed 42 — TEST + rerank

Dùng M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb. Bật GPU T4 x2, Internet ON.

Gắn hai Dataset:
- vuthetam/mscoco-2014, gồm dataset_coco.json và JPEG TEST.
- ducanh2403/objectdetectionecache, gồm objectdetectioncache.json.

Không cần Secret, checkpoint, visual-cache hay output notebook khác. Notebook tải gói ứng viên đã khóa SHA từ commit cố định. Checkpoint gốc ducanh2403/2-vi-cai-kia-qua-nhieu/v245, best epoch9 seed42. 25.000 ứng viên đã sinh ở TESTv248 được dùng nguyên vẹn. Đây là cấu hình CE đạt CIDEr121,41 đang dùng trong tóm tắt.

Chỉ chạy CLIP để chấm ảnh–văn bản và chọn câu bằng D/C/O=0,3/0,4/0,3. Sau đó chấm top1 và rerank bằng BLEU1/4, METEOR, ROUGE-L, CIDEr, SPICE, CHAIRs/i và Recall. NLL được giữ từ captioner cũ. Top1 phải khớp các điểm v248 trước khi báo COMPLETE. Không train, SCST hoặc decode lại.

WALL_HOURS=4 là giới hạn dừng cho cả setup/chấm, không phải dự báo thời gian. Caption và điểm CLIP được lưu trước CPU metrics để phục hồi khi scorer lỗi. Giữ toàn bộ Output và gửi m2_ce245_seed42_rerank_test5000_run1_review.zip.

Kiểm tra tác giả đã chạy: 25.000 ứng viên/text/receipt, endpoint sai bị chặn, sourceSHA/cú pháp theo hai cách đọc notebook, tải thử snapshot cố định và đối chiếu SHA. Notebook80.785bytes (<1MB). Chưa chạy GPU/CLIP/scorer, người dùng tự chạy Kaggle.
