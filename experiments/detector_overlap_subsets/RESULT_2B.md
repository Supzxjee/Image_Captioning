# Hoàn tất 2b: McNemar, kiểm tra CI trùng và đối chứng M2–Full

Ngày 07/12/2026. Chỉ dùng 5.000 ID và điểm/số đếm đã lưu; không chạy mô hình, scorer, Java hoặc Kaggle. Kết quả trước được giữ nguyên.

## 1. Điểm O: số câu hết cờ, mới có cờ và McNemar chính xác

b: caption trước có cờ CHAIR, sau không có cờ. c: trước không có cờ, sau có cờ. Đây là thay đổi cờ đối tượng COCO, không xác nhận toàn câu đã đúng. So sánh O là D+C → D+C+O trong cùng checkpoint/candidate pool.

| Giai đoạn | Nhóm / n | b: hết cờ | c: mới có cờ | CHAIRs trước → sau (%) | ΔCHAIRs [CI95%], điểm % | p chính xác | p Holm (6) |
|---|---|---:|---:|---|---|---:|---:|
| O sau CE seed43 | val2017 / 593 | 5 | 1 | 5,228 → 4,553 | -0,675 [-1,518; 0,000] | 0,21875 | 0,65625 |
| O sau CE seed43 | train2017 / 4407 | 44 | 2 | 4,493 → 3,540 | -0,953 [-1,271; -0,658] | 3,08e-11 | 1,54e-10 |
| O sau SCST seed43 | val2017 / 593 | 5 | 1 | 4,384 → 3,710 | -0,675 [-1,518; 0,000] | 0,21875 | 0,65625 |
| O sau SCST seed43 | train2017 / 4407 | 42 | 1 | 5,015 → 4,084 | -0,930 [-1,225; -0,658] | 1e-11 | 6e-11 |

Ở val2017, cả CE và SCST có b=5, c=1: p=0,21875 hai phía (7/32), không đủ bằng chứng ở mức0,05. Trên train2017, hai p rất nhỏ và vẫn dưới0,05 sau Holm. Điều này không chứng minh hiệu ứng khác nhau giữa hai nhóm: các CI tương tác đã tính trước vẫn chứa0.

## 2. Vì sao hai khoảng tin cậy val2017 giống nhau?

Hai cặp cùng n=593, b=5, c=1, nên véc-tơ chênh lệch cờ sau−trước đều gồm5 giá trị−1, 1 giá trị+1 và587 giá trị0. Mỗi ảnh được lấy lại với xác suất1/593. Phân phối bootstrap biên của chênh lệch CHAIRs vì vậy giống hệt nhau, dù các ảnh mang giá trị−1/+1 khác nhau. Hai véc-tơ theo ID không đồng nhất.

- CE hết cờ: 69138, 73702, 159112, 224675, 540280.
- CE mới có cờ: 64084.
- SCST hết cờ: 182417, 202001, 356424, 423971, 491497.
- SCST mới có cờ: 422998.

Các ID bất đồng của hai cặp không trùng nhau. Kiểm trực tiếp PMF bootstrap hữu hạn bằng chập593 phân phối {-1,0,+1} cho CI95% [-1,518; 0,000] và CI99,1667% [-1,855; 0,337] điểm phần trăm, khớp kết quả trước. Đây là kiểm tra phân phối bootstrap đã dùng, không biến percentile CI thành khoảng bảo đảm độ phủ chính xác. McNemar là phép kiểm khác; không suy p từ việc CI vừa chạm0.

## 3. Đóng góp gộp M3: M2-only → Full sau CE

Cả hai seed42, decoder parallel3 lớp, CE10 epoch, lấy top1 beam; không SCST hoặc rerank. M2-only nguồn checkpoint245/TEST248, Full là CE42 best9 có SHA đã kiểm trong INPUT_MANIFEST.json. M2-only bỏ cả hai adapter M3, giữ M1/M2 và decoder.

| Nhóm / n | b: hết cờ | c: mới có cờ | Caption có cờ trước → sau | CHAIRs trước → sau (%) | ΔCHAIRs [CI95%], điểm % | p chính xác | p Holm (6) |
|---|---:|---:|---|---|---|---:|---:|
| val2017 / 593 | 13 | 7 | 29 → 23 | 4,890 → 3,879 | -1,012 [-2,530; 0,506] | 0,26318 | 0,65625 |
| train2017 / 4407 | 119 | 88 | 206 → 175 | 4,674 → 3,971 | -0,703 [-1,339; -0,068] | 0,03680 | 0,14720 |

| Nhóm | Thang đo | M2-only | Full | Full−M2 [CI95%] |
|---|---|---:|---:|---|
| val2017 | CIDEr_x100 | 121,175 | 122,187 | 1,012 [-2,983; 4,943] |
| val2017 | CHAIRs_percent | 4,890 | 3,879 | -1,012 [-2,530; 0,506] |
| val2017 | CHAIRi_percent | 3,649 | 2,703 | -0,946 [-2,107; 0,201] |
| train2017 | CIDEr_x100 | 121,436 | 121,564 | 0,127 [-1,405; 1,661] |
| train2017 | CHAIRs_percent | 4,674 | 3,971 | -0,703 [-1,339; -0,068] |
| train2017 | CHAIRi_percent | 3,247 | 2,815 | -0,431 [-0,885; 0,026] |

**Đọc kết quả:** Trên593 ảnh, Full giảm ròng6 caption có cờ (29→23), CHAIRs giảm1,012 điểm phần trăm và CIDEr tăng1,012 điểm quan sát. Cả ba CI chênh lệch chứa0; p McNemar=0,26318. Chưa đủ bằng chứng xác nhận lợi ích M3 ở nhóm nhỏ, cũng không chứng minh M3 vô hiệu.

Trên4.407 ảnh, Full giảm ròng31 caption có cờ (206→175), CHAIRs giảm0,703 điểm phần trăm; p thô=0,03680 và CI95% CHAIRs loại0. Sau điều chỉnh Holm sáu phép kiểm, p=0,14720: kết quả không giữ ý nghĩa ở mức family-wise0,05. CI của CIDEr và CHAIRi vẫn chứa0. Không mô tả đây là bằng chứng mạnh cho tăng CIDEr hoặc giảm CHAIRi.

| Thang đo | (Full−M2 ở train2017) − (Full−M2 ở val2017) | CI95% pointwise |
|---|---:|---|
| CIDEr_x100 | -0,885 | [-5,095; 3,385] |
| CHAIRs_percent | 0,308 | [-1,287; 1,940] |
| CHAIRi_percent | 0,515 | [-0,716; 1,766] |

Cả ba CI tương tác chứa0: chưa chứng minh mức thay đổi do thêm M3 khác nhau giữa hai nhóm. Nhóm593 có mức giảm CHAIRs quan sát lớn hơn nhóm4407, nhưng bất định cao hơn. Không được suy kết quả một nhóm có ý nghĩa, nhóm kia không thành bằng chứng tương tác.

## 4. Phương pháp, giới hạn và khuyến nghị

McNemar chính xác hai phía dùng X~Binomial(b+c,0,5), p=min(1,2·P[X≤min(b,c)]). Tính bằng tổng hệ số nhị thức/Fraction, không chi-square, mid-p hoặc one-sided. Đây là định nghĩa exact dùng binomial trong [tài liệu statsmodels](https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html), đã kiểm07/12/2026. Báo cả p thô và Holm cho sáu phép McNemar mới (4 O+2 M3); không sửa family sáu CI bootstrap của lượt trước. Đây là phân tích hồi cứu theo yêu cầu mới.

100.000 paired image bootstrap mỗi nhóm, PCG64 seed20261207/08, batch64; cùng draw cho các cấu hình. Mỗi CI95% là pointwise; không điều chỉnh đồng thời các CI CIDEr/CHAIRi. CIDEr giữ reference-IDF toàn TEST gốc; CHAIRi tính lại ratio-of-totals cho từng replicate. Bootstrap theo ảnh có điều kiện trên checkpoint đã chọn, không đo độ lệch qua seed. Thời gian tính thống kê 42,889 giây CPU.

593 ảnh val2017 không thuộc train2017 YOLO nhưng vẫn dùng đánh giá detector; chưa loại trừ tiền huấn luyện CLIP/UPT và khác biệt nội dung hai nhóm. M2-only49.239.288 so Full53.183.736 tham số trainable, chênh3.944.448; so sánh đánh giá đóng góp gộp M3 (adapter+vùng/hình học+chữ), không cô lập mask hoặc text, không matched-capacity. Khởi tạo phần giữ lại được guard M2 kiểm với constructor Full cùng seed; không đồng nhất điều đó với kiểm tra lại toàn checkpoint lịch sử. Historical Full dùng patch staging khác direct-H5 của M2.

**Khuyến nghị cho bài báo:** Giữ M3 như một thiết kế tích hợp prompt gắn vùng, báo cáo mức cải thiện quan sát và độ bất định. Phép tách593/4407 chưa cung cấp bằng chứng mạnh để khẳng định riêng M3 giảm ảo giác trên ảnh không thuộc tập huấn luyện detector. Với O, giảm cờ được xác nhận trên nhóm4407, chưa trên593; không kết luận O chỉ hoạt động nhờ giao ảnh. Không thêm huấn luyện hoặc điều chỉnh từ TEST trong lượt này; chưa sửa bản thảo.

## 5. Artifacts và kiểm tra

`MCNEMAR_2B.csv`: đủ6 dòng b/c/bốn ô bảng ghép cặp, p thô và Holm. `M2_FULL_EFFECTS_2B.csv`:6 dòng điểm/CI ba metric. `B_C_IMAGE_IDS_2B.csv`:328 bản ghi ảnh/chuyển cờ để truy vết. `RESULT_2B.json`: mọi số đếm, ID, CI, kiểm tra trùng CI và SHA đầu vào. Giữ nguyên RESULT.json/CSV của lượt trước.

6 unit tests số học PASS. SciPy không có sẵn, không cài thêm; sáu p thực được kiểm độc lập bằng recurrence nhị thức floating-point, khớp tổng Fraction. Các điểm/cờ/CI O cũ tái lập đúng, kiểm bốn ô/numerator/CSV/SHA và sao chép Downloads; chi tiết CHECKS_2B.json. Không kiểm lại ảnh thủ công hoặc chạy scorer.
