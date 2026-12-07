# McNemar chính xác trên toàn TEST5000

07/12/2026. Cộng b/c từ hai nhóm và kiểm lại từng cờ trên PAIRED_INPUT.csv. b: trước có cờ CHAIR, sau không; c: trước không, sau có. Không chạy lại mô hình, scorer hoặc bootstrap.

| Cặp trước → sau | b | c | Số caption có cờ trước → sau | CHAIRs trước → sau (%) | Δ, điểm % | p exact hai phía | p Holm3 |
|---|---:|---:|---|---|---:|---:|---:|
| M2-only → Full, CE seed42 | 132 | 95 | 235 → 198 | 4.70 → 3.96 | -0.74 | 0.0166853159 | 0.0166853159 |
| D+C → D+C+O, CE seed43 | 49 | 3 | 229 → 183 | 4.58 → 3.66 | -0.92 | 1.04267706e-11 | 2.08535411e-11 |
| D+C → D+C+O, SCST seed43 | 47 | 2 | 247 → 202 | 4.94 → 4.04 | -0.90 | 4.35562697e-12 | 1.30668809e-11 |

McNemar kiểm tra b/c bằng Binomial(b+c,0.5), p=min(1,2P[X≤min(b,c)]), tính bằng Fraction chính xác; kiểm độc lập bằng recurrence nhị thức. Holm áp dụng cho ba kiểm định toàn5000 mới, không thay family6 của phân tích từng nhóm trước.

Cả ba cặp giảm CHAIRs trên toàn5000 và p sau Holm3 đều dưới0,05. Đây là bằng chứng thống kê theo ảnh cho đầu ra/checkpoint đã đánh giá. Với M2→Full, mức giảm ròng37 caption có cờ phản ánh đóng góp gộp M3; Full thêm3.944.448 tham số, không cô lập riêng text/mask. Không suy kiểm định cho CIDEr hoặc CHAIRi.

Việc có ý nghĩa trên toàn5000 không mâu thuẫn với chưa đủ bằng chứng trên593: mẫu lớn hơn có nhiều cặp bất đồng hơn. Kết quả toàn5000 không loại bỏ giới hạn giao ảnh detector (4407/5000 train2017); các kết quả phân nhóm/CI tương tác trước vẫn giữ nguyên. Một seed cho cặp M3; không suy tính ổn định qua seed hoặc bằng chứng nhân quả của từng thành phần. Không sửa bản thảo.

12 checks PASS: bốn ô cộng khớp direct flags, ID unions, binomial recurrence. Nguồn có SHA trong JSON. Helper exact/Holm đã qua6 unit tests ở2b; kiểm lại fixture trong lượt này. CSV/JSON giữ số đầy đủ.
