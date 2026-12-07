# Hoàn tất 2b — McNemar và M2–Full sau CE

Ngày 07/12/2026. Người dùng yêu cầu bổ sung số câu hết cờ (b), số câu mới có cờ (c), McNemar chính xác cho bốn dòng O trước đó; kiểm tra vì sao hai CI val2017 giống nhau; chạy cùng phân tích cho M2-only và Full sau CE trên hai nhóm. Đây là bổ sung hồi cứu sau kết quả phân nhóm, không phải đăng ký trước toàn bộ nghiên cứu. Giữ nguyên PROTOCOL.md/RESULT.json và dữ liệu gốc.

## Phạm vi đã chốt trước phép tính bổ sung

- Chỉ đọc PAIRED_INPUT.csv với SHA đã khóa và INPUT_MANIFEST.json/RESULT.json trước đó. Không model, Torch, scorer, Java, Kaggle hoặc sinh caption.
- Bốn cặp O: Full CE43 và SCST43, D+C → D+C+O trên val2017 (593) và train2017 (4407).
- Hai cặp kiến trúc: M2-only CE42 → Full CE42, đều top1 D, không rerank/SCST. Nguồn M2 checkpoint245/TEST248; Full historical CE42 best9 với SHA trong manifest. Cùng seed không có nghĩa mọi tensor khởi tạo chung; không suy luận vượt đối chứng đã có.
- Với mỗi cặp, b = trước có cờ, sau không; c = trước không, sau có cờ. Cờ là hallucinated_mentions>0 theo CHAIR, không phải xác nhận trực quan toàn caption đúng/sai. Xuất cả bốn ô bảng ghép cặp và ID ảnh b/c để kiểm tra.
- McNemar chính xác hai phía: dưới H0, b trong b+c bất đồng có phân phối Binomial(b+c, 0.5). p=min(1, 2*P[X<=min(b,c)]); b+c=0 thì p=1. Tính bằng tổng hệ số nhị thức và Fraction stdlib, không xấp xỉ chi-square, không mid-p, không one-sided. Kiểm tra độc lập với SciPy nếu đã cài; không cài thêm chỉ để kiểm.
- Báo p thô và Holm điều chỉnh cho sáu McNemar mới (4 O + 2 M2/Full), alpha0.05. Family này khác sáu CI CHAIRs cũ (4 O + 2 tương tác); không thay lại CI/family trước.
- M2→Full: chênh lệch Full−M2 cho CIDEr×100, CHAIRs% và CHAIRi%, 100000 paired image bootstrap/group, cùng cách lấy multinomial counts, cùng seed20261207/08 và batch64 như trước. CHAIRi ratio-of-totals, giữ TEST-IDF CIDEr. Báo percentile95% pointwise CI và tương tác train−val cho cả ba metric; không gán McNemar cho CIDEr/CHAIRi.
- Audit CI trùng: đối chiếu bảng n/b/c, toàn vector delta theo ID, giao tập ID b/c giữa CE/SCST, PMF bootstrap hữu hạn của delta CHAIRs từ phân phối {-1,0,+1}, và quantile tái lấy mẫu. Cùng n/b/c đủ cho cùng phân phối bootstrap của chênh lệch CHAIRs ngay cả khi khác ảnh. CI percentile không phải khoảng suy ra từ McNemar.
- Kiểm thử tình huống đối xứng, b+c=0, đổi thứ tự cặp, các giá trị binomial biết trước, PMF brute-force nhỏ, weighted/bootstrap pairing. Giữ SHA kết quả trước không đổi. Ghi số kiểm tra đã chạy, không gọi thống kê theo ảnh là phương sai qua seed.

## Diễn giải

593 ảnh không thuộc train2017 YOLO nhưng nằm trong val2017 detector-validation; không gọi hoàn toàn sạch. Nếu M2→Full giảm CHAIR quan sát nhưng CI/p chưa đủ, ghi đúng sự bất định; không suy M3 không có tác dụng. Cặp module không cô lập mask, text embedding hoặc ảnh hưởng số tham số; không biến thành bằng chứng nhân quả cho từng cơ chế. Không chọn checkpoint hoặc trọng số từ TEST, không tự sửa bài báo.

Tham chiếu định nghĩa exact McNemar: https://www.statsmodels.org/stable/generated/statsmodels.stats.contingency_tables.mcnemar.html (đã đọc 07/12/2026; exact dùng binomial, continuity correction chỉ cho chi-square).
