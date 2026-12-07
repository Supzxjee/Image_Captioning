# Việc 3 — bảy tổ hợp reranker, output v226

Hoàn tất 08/12/2026. Hai checkpoint Full seed43: CE179 và SCST epoch2 v202, mỗi checkpoint dùng cùng5000ảnh×5ứng viên. D: decoder, C: CLIP, O: nhất quán đối tượng theo detector. Các chỉ số nhân100; CHAIRs/i là%.

## CE43

| Tổ hợp | CIDEr | BLEU-4 | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|---:|
| D | 121.984 | 37.790 | 4.060 | 2.803 |
| C | 120.348 | 35.439 | 5.020 | 3.321 |
| O | 119.775 | 36.964 | 2.140 | 1.528 |
| DC | 124.458 | 37.461 | 4.580 | 3.055 |
| DO | 121.949 | 37.658 | 2.900 | 2.018 |
| CO | 120.534 | 35.479 | 4.100 | 2.744 |
| DCO | 124.364 | 37.417 | 3.660 | 2.451 |

## SCST2_43

| Tổ hợp | CIDEr | BLEU-4 | CHAIRs (%) | CHAIRi (%) |
|---|---:|---:|---:|---:|
| D | 132.547 | 40.356 | 5.420 | 3.558 |
| C | 130.220 | 38.906 | 5.220 | 3.415 |
| O | 130.639 | 39.715 | 2.520 | 1.749 |
| DC | 132.507 | 39.865 | 4.940 | 3.235 |
| DO | 132.556 | 40.381 | 3.780 | 2.503 |
| CO | 130.388 | 38.979 | 4.020 | 2.667 |
| DCO | 132.853 | 40.041 | 4.040 | 2.688 |

## Diễn giải

Sau CE, D+C có CIDEr cao nhất124,458 nhưng CHAIRs4,58% cao hơn D4,06%. Thêm O thành DCO giảm CHAIRs xuống3,66%, đổi lại CIDEr giảm0,0944 điểm. O đơn đạt CHAIRs thấp nhất2,14% nhưng CIDEr119,775; O là điểm nhất quán hỗ trợ, không thay được điểm chất lượng câu.

Sau SCST, DCO có CIDEr cao nhất132,853; DO có BLEU4 cao nhất40,381 và CHAIRs3,78% thấp hơn DCO4,04%. O đơn tiếp tục CHAIRs thấp nhất2,52%, nhưng CIDEr130,639 thấp hơn DCO2,214 điểm. DCO không thắng mọi thang đo; không chọn lại trọng số hoặc tổ hợp theo TEST này.

Vai trò C phụ thuộc checkpoint và tổ hợp: CE D→DC tăngCIDEr2,474 nhưng tăngCHAIRs0,52pp; SCST D→DC CIDEr−0,040 và CHAIRs−0,48pp. SCST DO→DCO tăngCIDEr0,297 nhưng CHAIRs tăng0,26pp. Vì vậy không kết luận mọi thành phần luôn cải thiện độc lập. Đây là phân tích các chính sách với tỷ lệ cố định, không phải bằng chứng tối ưu các nhánh đôi.

DCO thể hiện sự đánh đổi chất lượng–nhất quán; giữ cấu hình đã khóa. Các kiểm định O-vs-DC trước vẫn áp dụng vì câu/mốc được tái lập; lượt này không bổ sung kiểm định ý nghĩa cho mọi cặp hoặc chọn phương pháp mới từ TEST. O dùng YOLO, không phải nhãn xác nhận đối tượng thật sự vắng mặt; giới hạn giao4407ảnh train2017 và nhóm593val2017 vẫn giữ.

## VALID và giới hạn bằng chứng

Không có sweep VALID mới trong ZIP này. Bảng HISTORICAL_VALID_GRID_V190.csv là66bộ×2arms CONTROL180/PROMPT60 cũ, TUNE2000/CHECK3000, chỉ giữ bộ0,3/0,4/0,3 theojointguards. Không gọi đó là chọn tối ưu trên CE179/SCST202 hoặc chứng minh nguồn gốc lựa chọn ban đầu. Không sửa lịch sử hoặc dùng TEST để lấp khoảng trống này.

## Kiểm tra

216 checks PASS:66textcacheSHA, source/snapshot/weights,14captioncohorts/exactselection, CHAIRcounts vàCIDErmean,6historicalcontrols,14CSVrows. BLEU4 là kết quả scorer người dùng chạy; local chỉ kiểmmetadata/nguồn và replaymốc, không chạy scorer/Java/model. ZIP complete=true, không failure.txt. Output v226 do người dùng xác nhận; owner/slug tiếp nối context, không tảiAPI để kiểm. Không sửa manuscript.
