# Kết quả theo giao ảnh huấn luyện detector

**Kết luận:** O vẫn giảm ròng 4 caption có cờ trên nhóm593 ở cả CE và SCST, nhưng CI95% chạm0 và CI điều chỉnh chứa0. Chưa đủ bằng chứng về lợi ích giảm ảo giác trên nhóm nhỏ này; cũng không chứng minh O mất tác dụng hoặc lợi ích chỉ do giao ảnh tiền huấn luyện. Tương tác hiệu ứng giữa hai nhóm không rõ ràng.

Hoàn tất07/12/2026. Phân tích11 cấu hình đã có, giữ 5000ID/caption/reference, không chạy captioner/scorer/Java/GPU/Kaggle. Nhóm val2017 gồm593 ảnh không thuộc train2017 chuẩn của YOLO; chúng vẫn là tập đánh giá detector, nên không gọi hoàn toàn sạch. Nhóm train2017 gồm4407 ảnh có giao tập huấn luyện detector. Các nguồn tiếp xúc khác như CLIP/UPT chưa được loại trừ.

## Điểm và khoảng tin cậy theo nhóm

Mỗi ô ghi điểm [CI95% pointwise]. CIDEr nhân100; CHAIRs/CHAIRi là%. CIDEr giữ nguyên reference IDF của toàn TEST; CHAIRi là tỷ lệ tổng mentions. Các khoảng cho từng cấu hình không phải CI cho chênh lệch giữa mô hình.

### 593 ảnh val2017: không thuộc train2017 của YOLO

| Cấu hình | CIDEr | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|
| Baseline CE seed42 · D | 119,312 [112,933; 125,832] | 5,396 [3,710; 7,251] | 3,842 [2,581; 5,216] |
| M2-only CE seed42 · D | 121,175 [114,747; 127,726] | 4,890 [3,204; 6,745] | 3,649 [2,376; 5,034] |
| Full CE seed42 · D | 122,187 [115,790; 128,707] | 3,879 [2,361; 5,565] | 2,703 [1,665; 3,855] |
| Full CE seed42 · D+C+O | 125,109 [118,764; 131,578] | 4,216 [2,698; 5,902] | 2,894 [1,812; 4,090] |
| Full CE seed43 · D | 122,572 [116,125; 129,104] | 4,384 [2,867; 6,071] | 2,958 [1,912; 4,110] |
| Full CE seed43 · D+C | 125,937 [119,717; 132,218] | 5,228 [3,541; 7,083] | 3,370 [2,275; 4,555] |
| Full CE seed43 · D+C+O | 125,665 [119,493; 131,913] | 4,553 [3,035; 6,239] | 2,957 [1,927; 4,082] |
| Full SCST2 seed43 · D | 135,895 [129,239; 142,637] | 5,228 [3,541; 7,083] | 3,448 [2,301; 4,696] |
| Full SCST2 seed43 · D+C | 135,891 [129,418; 142,427] | 4,384 [2,867; 6,071] | 2,911 [1,848; 4,075] |
| Full SCST2 seed43 · D+C+O | 136,314 [129,790; 142,901] | 3,710 [2,192; 5,228] | 2,500 [1,496; 3,608] |
| Baseline SCST2 seed42 · D | 129,166 [122,656; 135,758] | 7,251 [5,228; 9,444] | 4,767 [3,427; 6,200] |

### 4.407 ảnh train2017: giao tập huấn luyện YOLO

| Cấu hình | CIDEr | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|
| Baseline CE seed42 · D | 120,049 [117,712; 122,392] | 5,196 [4,561; 5,854] | 3,664 [3,209; 4,134] |
| M2-only CE seed42 · D | 121,436 [119,071; 123,793] | 4,674 [4,062; 5,310] | 3,247 [2,824; 3,686] |
| Full CE seed42 · D | 121,564 [119,233; 123,902] | 3,971 [3,404; 4,561] | 2,815 [2,409; 3,239] |
| Full CE seed42 · D+C+O | 125,247 [122,948; 127,539] | 3,199 [2,678; 3,721] | 2,177 [1,830; 2,539] |
| Full CE seed43 · D | 121,905 [119,585; 124,229] | 4,016 [3,449; 4,606] | 2,783 [2,390; 3,190] |
| Full CE seed43 · D+C | 124,259 [121,965; 126,564] | 4,493 [3,903; 5,106] | 3,011 [2,608; 3,428] |
| Full CE seed43 · D+C+O | 124,189 [121,890; 126,487] | 3,540 [2,995; 4,107] | 2,382 [2,022; 2,756] |
| Full SCST2 seed43 · D | 132,097 [129,729; 134,462] | 5,446 [4,788; 6,127] | 3,573 [3,137; 4,022] |
| Full SCST2 seed43 · D+C | 132,052 [129,761; 134,334] | 5,015 [4,379; 5,673] | 3,279 [2,862; 3,707] |
| Full SCST2 seed43 · D+C+O | 132,387 [130,089; 134,682] | 4,084 [3,517; 4,674] | 2,714 [2,330; 3,111] |
| Baseline SCST2 seed42 · D | 128,297 [125,963; 130,632] | 7,170 [6,422; 7,942] | 4,683 [4,192; 5,192] |

Baseline–M2–Full CE seed42 là nhóm so kiến trúc; Full CE/SCST seed43 dùng so rerank cùng lineage. Baseline SCST seed42 ghi bổ sung, không là đối chứng matched-seed cho Full SCST43. Full CE42 chưa có DC, Baseline/M2 chưa có các output rerank tương ứng: không tự sinh hoặc điền giá trị còn thiếu. Mỗi checkpoint có candidate pool riêng; D/DC/DCO trong một checkpoint dùng cùng5 ứng viên mỗi ảnh.

## Đóng góp O: D+C+O trừ D+C

CHAIR âm có lợi cho O; chênh lệch CHAIR là điểm phần trăm. Hai giai đoạn CE43/SCST43 dùng nguồn179/202, ứng viên183/202, kết quả DC225 và DCO183/223.

| Giai đoạn / nhóm | CHAIRs DC | CHAIRs DCO | Chênh lệch | CI95% | CI99,17% family6 | Sửa / phát sinh cờ |
|---|---:|---:|---:|---|---|---:|
| CE43 / val2017 (n=593) | 5,228 | 4,553 | -0,675 | [-1,518; 0,000] | [-1,855; 0,337] | 5 / 1 |
| CE43 / train2017 (n=4407) | 4,493 | 3,540 | -0,953 | [-1,271; -0,658] | [-1,384; -0,567] | 44 / 2 |
| SCST43 / val2017 (n=593) | 4,384 | 3,710 | -0,675 | [-1,518; 0,000] | [-1,855; 0,337] | 5 / 1 |
| SCST43 / train2017 (n=4407) | 5,015 | 4,084 | -0,930 | [-1,225; -0,658] | [-1,339; -0,567] | 42 / 1 |

Ở nhóm593: CE31→27 caption có cờ, SCST26→22; mỗi giai đoạn sửa5/phát sinh1. CI95% chạm0 không phải bằng chứng O không tác dụng. Sau điều chỉnh family6, cả hai CI là[−1,855;+0,337]điểm phần trăm. CHAIRi cũng có CI chứa0.

| Giai đoạn / nhóm | ΔCIDEr [CI95%] | ΔCHAIRi [CI95%] |
|---|---|---|
| CE43 / val2017 | -0,272 [-1,161; 0,591] | -0,412 [-0,953; 0,040] |
| CE43 / train2017 | -0,071 [-0,436; 0,288] | -0,630 [-0,833; -0,437] |
| SCST43 / val2017 | 0,423 [-1,082; 1,915] | -0,411 [-0,932; 0,021] |
| SCST43 / train2017 | 0,335 [0,067; 0,621] | -0,565 [-0,751; -0,393] |

## Hai nhóm có hiệu ứng khác nhau không?

| Giai đoạn | (DCO−DC ở train2017) − (DCO−DC ở val2017), CHAIRs pp | CI95% | CI99,17% |
|---|---:|---|---|
| CE43 | -0,278 | [-1,089; 0,633] | [-1,349; 0,983] |
| SCST43 | -0,256 | [-1,070; 0,655] | [-1,336; 1,015] |

Hai CI tương tác chứa0. Do đó không được suy từ “train2017 có CI loại0, val2017 không” rằng hiệu ứng chỉ tồn tại trên ảnh từng được detector học. Điểm ở nhóm nhỏ còn bất định; thành phần/nội dung ảnh hai nhóm cũng khác nhau nên phân tích này không định lượng tác động nhân quả của giao ảnh.

## Cách trình bày đóng góp sau phép kiểm tra

**Thu hẹp claim giảm ảo giác độc lập detector; không kết luận O mất tác dụng.** Cũng chưa nên chuyển thành claim riêng O làm tăng chất lượng caption trên nhóm593: CI của ΔCIDEr đều chứa0 (CE có điểm âm, SCST có điểm dương). Có thể nhấn mạnh thiết kế lựa chọn nhiều tín hiệu và đánh đổi chất lượng–tính nhất quán, rồi báo cáo hiệu quả có điều kiện.

> Đề xuất cơ chế xếp hạng chú thích kết hợp điểm của bộ giải mã, độ phù hợp ảnh–văn bản và tín hiệu nhất quán đối tượng để lựa chọn giữa các câu ứng viên. Đánh giá thực nghiệm phân tích đồng thời chất lượng chú thích và ảo giác đối tượng, làm rõ lợi ích bổ sung cũng như giới hạn phụ thuộc dữ liệu tiền huấn luyện của bộ phát hiện.

> Trên nhóm593 ảnh không thuộc train2017 của detector, việc bổ sung điểm đối tượng giảm CHAIRs quan sát ở cả hai checkpoint, nhưng khoảng tin cậy bootstrap chưa loại trừ chênh lệch bằng0. Vì vậy, nghiên cứu chưa khẳng định khả năng giảm ảo giác tổng quát độc lập với nguồn tiền huấn luyện detector.

Toàn bộ rerank CE42 trên nhóm593 tăng CIDEr quan sát122,187→125,109 nhưng CHAIRs3,879→4,216%; CE43 D→DCO cũng CHAIRs4,384→4,553%. SCST43 D→DCO giảm5,228→3,710% theo điểm quan sát. Không thể mô tả mọi cấu hình rerank là đồng thời tăng chất lượng và giảm ảo giác. Không chọn lại checkpoint/weights từ các subset. Đoạn trên là đề xuất câu chữ trong báo cáo kiểm tra, chưa sửa bản thảo/Word/LaTeX.

## Phương pháp, kiểm tra và khả năng tái lập

100.000 paired bootstrap/group, lấy mẫu theo ảnh có hoàn lại bằng multinomial counts, PCG64 seeds20261207/20261208; batch64. CIDEr là trung bình saved scores với IDF gốc giữ cố định; CHAIRs là mean(flag), CHAIRi là ratio-of-totals tính lại trong từng replicate. CI percentile95% pointwise; family chính gồm4 stratum-specific O-CHAIRs contrasts và2 tương tác, bổ sung Bonferroni99,1667% (độ phủ xấp xỉ bootstrap). Không p-value, không seed variance. Thống kê CPU 53,21giây; không phải inference/training.

Năm unit tests PASS: pairing/row order/duplicates, counts, ratio-of-totals, denominator0, weighted-statistics khớp explicit repeated rows, deterministic batch invariance. Dữ liệu11 cấu hình khớp toàn bộ aggregateTEST ban đầu và cùng5000ID/references; group counts ghép lại đúng tử/mẫu số, không lấy trung bình CHAIRi. Các cache có sẵn được kiểmSHA; cache lịch sử CE42 rerank chỉ lưu metadata nhỏ nên đọc đúng5textmembers còn thiếu từ ZIP cũ sau khi xác minh SHA, rồi lưu cache cho các lượt sau.

Artifacts: `RESULT.json`, `INPUT_MANIFEST.json`, `PAIRED_INPUT.csv`, `METRICS_BY_SPLIT.csv`, `O_EFFECTS_BY_SPLIT.csv`, `CHECKS.json`, mã dựng dữ liệu/bootstrapping/unit tests. CSV paired đủ chạy lại thống kê mà không cần checkpoint hoặc scorer. Metadata SHA/chỉ số không xác minh tính đúng thị giác của từng cờ CHAIR; không suy luận quan hệ/thuộc tính/hành động từ CHAIR.
