# Kết quả M2 sau CE trên TEST qua ba seed 42, 43 và 44

Các điểm chất lượng được nhân 100. CHAIR và recall được báo cáo theo phần trăm. Độ lệch chuẩn mẫu được tính trên ba lượt chạy, với mẫu số n−1=2, từ các giá trị chưa làm tròn.

| Seed | M2 CIDEr | M2 CHAIRs% | M2+RR CIDEr | M2+RR CHAIRs% |
|---|---:|---:|---:|---:|
|42|121.41|4.70|123.41|3.76|
|43|121.62|4.86|124.44|4.18|
|44|121.89|5.02|123.61|3.90|

| Độ đo | M2 mean±SD | M2+RR mean±SD |
|---|---:|---:|
|BLEU_1|77.77 ± 0.23|78.16 ± 0.20|
|BLEU_4|38.05 ± 0.11|37.52 ± 0.22|
|METEOR|28.76 ± 0.11|29.29 ± 0.14|
|ROUGE_L|58.02 ± 0.07|58.29 ± 0.11|
|CIDEr|121.64 ± 0.24|123.82 ± 0.55|
|SPICE|21.81 ± 0.09|22.63 ± 0.14|
|CHAIRs|4.86 ± 0.16|3.95 ± 0.21|
|CHAIRi|3.41 ± 0.11|2.68 ± 0.12|
|Recall|43.70 ± 0.22|44.98 ± 0.17|

Ba cấu hình đều được huấn luyện CE trong 10 epoch và chọn checkpoint theo CIDEr cao nhất trên VALID. Giải mã dùng FP32, beam size 5, tối đa 20 token và log-probability chưa chuẩn hóa theo độ dài. Rerank giữ trọng số D/C/O=0,3/0,4/0,3. Đã đối chiếu chú thích tham chiếu, vocabulary, bộ chấm, CLIP, SHA ảnh, dữ liệu detector và cấu hình beam. Không chạy lại mô hình hoặc bộ chấm trên máy local.

Rerank tăng CIDEr, giảm CHAIRs và tăng recall ở cả ba seed. BLEU-4 giảm ở cả ba seed. Baseline hiện chưa có đủ ba seed để báo cáo độ lệch chuẩn tương ứng. Độ lệch chuẩn ở đây mô tả biến thiên giữa các seed, không phải khoảng tin cậy bootstrap theo ảnh.