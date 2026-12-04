# Rerank component ablation — 04/12/2026, chốt trước triển khai

Người dùng đồng ý thực hiện phần bổ sung ưu tiên sau rà soát thiếu kết quả. Phạm vi lượt này: **D, D+C, D+C+O** trên đúng ứng viên Full B16 seed43 SCST epoch2 đã lưu. Không triển khai ablation mặt nạ/train mới, không RCA, không tự chạy mô hình/scorer local hoặc Kaggle. Người dùng chạy notebook CPU.

## Câu hỏi và nguồn

Điểm nhất quán đối tượng O giúp thêm gì ngoài điểm CLIP C và decoder D? D và D+C+O cũng là hai mốc kiểm tra dữ liệu đầu vào; kết quả của chúng đã được audit. Nguồn user-confirmed `ducanh3/notebook7bc83c4c76/v202`, checkpoint epoch2 SHA `5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb`. Beam5/max20,5000TEST,25000candidates, chưa thay trọng số mô hình. Dùng textcache đã audit, không mở ZIP lại.

Input snapshot gồm beam captions/logprobs, CLIP scores, nhãn detector đã lọc, caption D và D+C+O đã chọn, references chỉ phục vụ đánh giá, evaluator/source/receipt seals. Không ảnh/trọng số. Mã chọn câu không nhận references.

## Quy tắc khóa

- D: chọn theo raw cumulative logprob, không length normalization, tie theo beam sớm.
- D+C: giữ tỷ lệ decoder:CLIP **3:4**; chuẩn hóa trọng số thành3/7 và4/7. Không chuyển trọng số O bị bỏ sang D (không dùng0.6D+0.4C).
- D+C+O: giữ0.3D+0.4C+0.3O. D,C min–max trong từng5beam, constant→all1; O theo công thức/alias detector của lượt gốc. Reuse nguyên mã scorer object/multiscore gốc.

Không tuning/đổi weight/threshold từ TEST, không chọn nhánh có điểm cao nhất để thay kết quả chính. Đây là phân tích bổ sung trên TEST đã được quan sát lịch sử; không gọi untouched test. Các nhánh có cùng candidate pool và captioner nên tách tác dụng lựa chọn khỏi huấn luyện, nhưng O vẫn là heuristic theo detector, không ground truth.

## Đánh giá và kiểm tra

Chuẩn bị notebook local tự chứa snapshot nén và source SHA. Không cần Dataset/Secret/GPU/API tải output. Trước scoring phải replay chính xác captions D và D+C+O, IDs/beam count/scores/selection/nguồn; malformed/nonfinite/duplicate→dừng. Local chỉ metadata, AST và stdlib/mock, không import Torch hoặc metric scorer.

User-run CPU: evaluator COCO1.2, Java8/Stanford3.6/CHAIR standalone và normalization như nguồn202. Replay BLEU1/4,CIDEr,ROUGE và CHAIR của hai mốc; chấm đủ8metric cho D+C. METEOR/SPICE của D và D+C+O được mang từ kết quả đã audit sau khi exact-caption/source/evaluator checks PASS; ghi rõ reused, không giả đã tính lại. Lưu captions/ranks/per-image scores/CHAIR counts/phase receipts, metrics raw và×100. COMPLETE chỉ khi đủ8metric, không lỗi/thiếu cohort.

Cap4h CPU là giới hạn dừng, không ETA/billing. Heartbeat/log và reviewZIP trong finally; bảo toàn toàn bộ Output nếu scorer/Java/dependency lỗi, không retry tự động. Thí nghiệm chưa chạy; không chỉnh bài báo hay công bố kết luận trước output người dùng.

## Chuẩn bị và bàn giao04/12

PREPARED: notebook `FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU.ipynb`, bản cùngSHA ở Downloads (`DELIVERY.json`). Bộ dựng replay đúng caption/rank của cả hai mốc trên5000ảnh; `author_checks.py` kiểm source/cell/gzip/snapshot/input-originSHA,8stdlibtests và6mock từ chối thiếu/corruptphase. `AUTHOR_CHECKS.json` ghi kiểm tra cụ thể. Không chạy scorer/Java/model/Kaggle local, không có số mới. Chọn Accelerator=None, InternetON, không cần Input/Secret; người dùng Save & Run All rồi gửi reviewZIP. Giữ toàn bộ Output nếu lỗi.

## Sửa đóng gói04/12 — sau lỗi commit notebook

Kaggle từ chối bản nhúng vì kernel source phải dưới1MB; notebook đã giao có1.809.013bytes. Kiểm tra trước chưa bao gồm giới hạn kích thước này. Tách đúng snapshot gzip hiện có ra file riêng, byte/SHA giữ nguyên, đặt trên repo đã được phép dùng; notebook tải tự động từ commit cố định và kiểm cả SHA nén/giải nén trước khi sử dụng. Không yêu cầu Dataset/Secret/GPU mới, không đổi D/DC/DCO, candidate pool, scorers, cap hoặc nguồn202. Giữ bản nhúng cũ trong Git; giao file `_V2.ipynb` nhỏ hơn1.000.000bytes và thêm kiểm kích thước nguồn lẫn toàn file, tải snapshot đúng/sai/thiếu bằng mock. Đây là sửa lỗi phân phối, chưa có lượt chạy hoặc kết quả mới.

V2 PREPARED: notebook47.203bytes/kernel43.604bytes, dưới1.000.000. Gzip snapshot1.321.990bytes giữ nguyên cả SHA nén và JSON; URL commit d79beac publicGET+SHA PASS. All8 scorer/selector sourceSHA unchanged;8stdlib+6completion mock+6download mock PASS, không chạy Java/scorer/model/Kaggle. Downloads V2 SHA verified (`DELIVERY_V2.json`); bản V1 giữ nguyên. Người dùng import V2, CPU/InternetON, không thêmInput; output_v2 khác tên để bảo toàn output cũ.

## Kết quả04/12 — COMPLETE v223

[Báo cáo](RESULT_V223.md), [audit](RESULT_V223.json). Người dùng gửi reviewZIP và xác nhận version223, owner/slug tiếp nối ducanh3/notebook7bc83c4c76; nguồn mô hình/ứng viên v202 không đổi. DC→DCO: CIDEr132,5074→132,8530, CHAIRs4,94→4,04%; theo CHAIR sửa47/phát sinh2, đổi172caption. Audit nguồn/cohort/selection/score/counts PASS. Không tuning hoặc mở thử nghiệm khác, chưa sửa manuscript. Không gọi CIDEr tăng có ý nghĩa thống kê hay bằng chứng riêng về M3/quan hệ.
