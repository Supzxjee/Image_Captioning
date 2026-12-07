# Kết quả theo giao ảnh detector — 07/12/2026

Người dùng yêu cầu tách Baseline, M2-only, Full và các đầu ra rerank đã sinh theo 593 ID val2017 và 4.407 ID train2017; tính CIDEr/CHAIRs/CHAIRi và bootstrap so DC với DCO, rồi giới hạn lại diễn giải đóng góp nếu cần. Đây là phân tích hồi cứu theo yêu cầu sau khi đã thấy toàn bộ TEST; không tuning hoặc chọn checkpoint/weights mới.

Không chạy mô hình, scorer, Java hoặc Kaggle. Chỉ dùng Python/NumPy để ghép ID, lấy trung bình điểm CIDEr từng ảnh và tổng hợp số đếm CHAIR đã lưu. Không sinh câu mới. Không sửa bài báo/Word/LaTeX khi chưa được yêu cầu.

## Nhóm ảnh và cấu hình

Khóa ID theo `experiments/detector_training_overlap/RESULT.json`: val2017=593, train2017=4407, rời nhau và hợp đúng TEST5000 của pipeline. Gọi rõ val2017 là **không thuộc tập gradient training train2017 của YOLO**; không gọi hoàn toàn sạch, vì val2017 dùng đánh giá/chọn detector. Cách chia không đo các nguồn tiếp xúc dữ liệu khác như CLIP/UPT.

Baseline CE42 v188/TEST189, M2 CE42 v245/TEST248 và Full CE42 best9: so kiến trúc cùng seed, D top1. Full CE42 DCO đã có được ghi bổ sung, không tạo DC42 còn thiếu. Các cặp rerank chính: Full CE43 v179/candidates183/DC225 và Full SCST43 v202/DC-DCO223, cùng lineage; mỗi giai đoạn giữ candidate pool riêng. Baseline SCST2 seed42 v209 ghi riêng nếu đủ cache, không gọi so với Full SCST43 là matched-seed. Chỉ dùng đầu ra đã có; không tự tạo rerank Baseline/M2 chưa chạy.

## Thống kê khóa trước khi lọc kết quả

- CIDEr: trung bình saved per-image CIDEr ×100, **giữ IDF từ toàn TEST gốc**. Không dựng lại document frequencies cho 593 hoặc4407, không gọi là chạy lại scorer trên subset.
- CHAIRs: số caption có ít nhất một hallucinated mention / số ảnh ×100.
- CHAIRi: tổng hallucinated mentions / tổng object mentions ×100; không trung bình per-caption ratios. Lưu tử/mẫu và số cờ cụ thể.
- Bootstrap theo ảnh trong từng nhóm, lấy có hoàn lại, paired cùng draw cho mọi cấu hình. 100.000 replicates, NumPy PCG64 seed20261207 cho val2017, seed20261208 cho train2017. Giữ nhãn phân nhóm cố định. Sử dụng multinomial image counts tương đương bootstrap lấy n ảnh có hoàn lại, batch64 chỉ giới hạn RAM; reject denominator0.
- Lưu điểm và percentile95% pointwise CI của cả ba metric cho mỗi cấu hình, cũng như DCO−DC ở CE43 và SCST43. CHAIRs/CHAIRi âm tốt hơn, CIDEr dương tốt hơn.
- Bốn endpoint chính: DCO−DC CHAIRs ở CE/SCST × hai nhóm. Hai endpoint chính bổ sung: tương tác (DCO−DC ở train2017) − (DCO−DC ở val2017), theo CE vàSCST; draws giữa hai nhóm độc lập. Báo cáo thêm Bonferroni99,1667% CI cho family6 endpoint CHAIRs, dựa trên xấp xỉ bootstrap. Không dùng so sánh “một CI có0, một không” để kết luận hai nhóm có hiệu ứng khác nhau.
- CI chứa0 là chưa đủ bằng chứng, không chứng minh O không tác dụng. Một dòng mô hình huấn luyện; bootstrap theo ảnh không đo seed variance hoặc loại bỏ confounding khác nhau về nội dung ảnh hai nhóm. Không p-value/tune.

## Kiểm tra và kết luận

Xác minh hash/nguồn checkpoint, caption–CHAIR linkage, cùng5000ID/reference, toàn bộ điểm tổng hợp và numerator/denominator khớp audit trước. Lưu CSV từng ảnh đủ chạy lại số liệu không cần model/scorer và hash manifest. Test đảo thứ tự, trùng/thiếuID, ratio-of-totals, paired identity, denominator0, equivalence weighted statistics và deterministic batch invariance trước bootstrap.

Chưa chốt diễn giải ảnh hưởng của O trước kết quả phân nhóm. Nếu nhóm593 không có bằng chứng giảm CHAIR, hạ claim về độ khái quát giảm hallucination, trình bày đúng chất lượng caption và điều kiện detector; không thay claim bằng chất lượng nếu CIDEr cũng không ủng hộ. Dù có giảm trên593, không gọi đó là bằng chứng nhân quả loại bỏ pretraining overlap. Lượt này lưu khuyến nghị câu chữ, không tự sửa bản thảo.
