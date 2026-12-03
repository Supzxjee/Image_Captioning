# Full B16 + RCA-ROI run1 — PARTIAL, 03/12/2026

ZIP người dùng: `full_b16_m3_rca_seed42_run1_review.zip`; Save Version/notebook đang chờ xác nhận. [Audit JSON](RUN1_RESULT.json), [ZIP inventory](RUN1_ZIP_INVENTORY.json). Đọc ZIP một lần, cache122textfiles/16.31MB; không load binary/Torch/scorer local.

## Kết luận

Có tín hiệu CIDEr khả quan trên VALID5000, nhưng **chưa hoàn tất CE10 và chưa chấm CHAIR**. Best đã đánh giá là epoch8, CIDEr121.4073, so Full B16 cũ epoch8 120.1769 (+1.2303), hoặc best9 của Full cũ120.2955 (+1.1117). Chưa được gọi là kết quả TEST, cải thiện hallucination hoặc bằng chứng nhân quả riêng RCA: một seed, VALID đã dùng phát triển, thêm TRAIN instance annotation và so lịch sử local-stage/directH5.

| Epoch | Full B16 cũ | Full B16 + RCA | Chênh CIDEr |
|---|---:|---:|---:|
| 1 | 98.6734 | 97.1141 | −1.5593 |
| 2 | 108.6790 | 109.6337 | +0.9547 |
| 3 | 113.7117 | 113.6711 | −0.0406 |
| 4 | 114.0713 | 114.7903 | +0.7190 |
| 5 | 118.4884 | 117.6373 | −0.8511 |
| 6 | 118.1729 | 118.3490 | +0.1761 |
| 7 | 119.1454 | 119.7203 | +0.5750 |
| 8 | 120.1769 | 121.4073 | +1.2303 |

Các điểm ở bảng là VALID5000, nhân100. Gain không đều ở mọi epoch. NLL epoch8 RCA2.164885 so cũ2.163523, không cải thiện. Độ dài câu9.2758 so cũ9.2234 từ; không có caption≤2từ. CIDEr tăng không tự xác nhận grounding/action/relation đúng.

## Trạng thái và nguồn tiếp tục

Hoàn tất đánh giá epochs1–8; checkpoint gần nhất epoch9/cursor13812, update155500/177110 (87.80%),4,975,960/5,667,470 captionevents. Còn3899update của epoch9 và17711update epoch10: **21610update**,691510events, thêm hai lần VALID và scoring cuối theo protocol.

- Latest `checkpoint.bin`: receipt SHA `10a22ef0c3c5d607130e2856768d54547fd9a58c0d41974c19e718e12f9c8bc2`, update155500.
- Best `best.bin`: epoch8, SHA `b00f01207a6cd12f738502091c26870202f674eb4507ee0238c73b20aa59b3e0`.
- Lỗi ngoài worker: `KeyboardInterrupt` khi parent đợi log. Không có bằng chứng OOM/NaN/guardfailure; không phân biệt được stop thủ công và platforminterrupt từ ZIP.
- Log cuối ở update155488, worker42982.62s≈11h56m23. Không đồng nhất workerseconds với tổng phiên/billing. Median30điểm log cuối≈0.25868s/update: riêng21610update≈1h33m10, chưa tính setup/VALID/scoring và không phải cam kết thời gian.

Giữ toàn bộ Output chứa latest+best+metadata/history. Không restart từ đầu hoặc resume chỉ best8: phải phục hồi latest155500 cùng optimizer/RNG/cursor, giữ best8 để so VALID. Chưa chuẩn bị notebook API resume khi chưa biết nguồn version chính xác; không tự chạy thêm hoặc chấm TEST.

## Kiểm tra thực tế

271 kiểm tra metadata/hash/tổng hợp PASS: 47sourceSHA khớp notebook đã giao;122textcacheCRC/SHA;48evaluationseals;40000caption của tám lần VALID cùng5000IDs;CIDEr mean/NLL aggregates/wordcounts;receipt/progress/logSHA/selection. User-run CUDA: Torch2.11cu128,2GPU/NCCL,Accelerate1.15/FP32. Hai rank RCA guards xác nhận53,183,736params, gradients tới Wtext/Wroi thật, padded/empty handling, inference parity; jointCE+RCA first32/tail27 gradients khớp reference. Đây là bằng chứng từ output người dùng, không replay local. Binary weights không có trong ZIP, SHA chỉ là receipt.

Manifest cache ghi113287TRAIN,65072ảnh có cặp (57.44%),134436/335723native slots (40.04%),231668cặp,78lớppositive. Producer hashes khớp47sources. Teacher/candidate/rule nguồnTRAIN được giữ; vẫn có giả định compatibility rawCLS thiếu revision với officialB16. Không audit lại pixel/GT hoặc mở npy trong ZIP này vì chúng không được đóng vào review.

RCA loss medianlog giảm0.01854(epoch1)→0.00315(epoch8); median weighted training accuracy=1 ngay epoch1. Điều này cho thấy mục tiêu cặp TRAIN nhanh bão hòa; **không** diễn giải thành100% nhận diện hoặc100% căn chỉnh ở ảnh chưa thấy. Không đổi temperature/lambda/negative policy từ kết quả giữa lượt. Khuyến nghị hoàn thành hai epoch còn lại theo đúng recipe, rồi so CIDEr và CHAIR cùng checkpoint đã chọn trên VALID.
