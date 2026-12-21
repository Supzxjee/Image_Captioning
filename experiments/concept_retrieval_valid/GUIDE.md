# Khảo sát concept recall@K trước train

Mở Downloads/CONCEPT_RETRIEVAL_VALID5000_CLIP_B16.ipynb trên Kaggle. Chọn GPU T4, Internet ON. Nếu T4x2, chỉ dùng GPU0. Gắn Dataset vuthetam/mscoco-2014 gồm dataset_coco.json và JPEG trong images/train2014/val2014 hoặc trực tiếp train2014/val2014. Bật Secret codex hoặc KAGGLE_API_TOKEN có quyền đọc nguồn bank ducanh2403/2-vi-cai-kia-qua-nhieu/245. Không cần cache patch/prompt/detector; không tải checkpoint captioner để chạy caption, chỉ dùng bank cố định trong checkpoint.

CHECKPOINT_ROOT để trống dùng API exact version, hoặc điền best.bin/root đã mount đúng SHA. Không dùng OpenAI/Gemini API key. Không train, không SCST, không dùng TEST. Lưu tham chiếu, vector ảnh global projected512, bank vectors, image SHA, top128noun/top64verb và điểm. Giữ toàn bộ Output để lần sau phân tích bằng CPU, không mã hóa ảnh lại. sample20.html chứa ảnh thật và5caption/topK để kiểm tra thủ công.

Mỗi kiểu tính bốn K: noun16/32/64/128, verb8/16/32/64. metrics.csv có prior TRAIN cùng K, micro/macro recall trong bank, recall trên toàn reference, bank coverage và reference overlap@K. Reference dùng tập lemma duy nhất trong5caption mỗi ảnh. Không lấy khái niệm không xuất hiện trong reference làm bằng chứng hallucination. Không tự động chọnK; chờ xem đánh đổi độ bao phủ/nhiễu.

Gửi concept_retrieval_valid5000_run1_review.zip sau khi hoàn tất. Review gồm JSON/CSV/HTML/log/source, không chứa tensor cache npy/npz. 2h là cap dừng an toàn, không phải ETA. Đã kiểm tra static và mock metric; chưa chạy checkpoint, spaCy, CLIP hay CUDA trên host.
