BẢN THẢO LATEX V16 — BẢN RÚT GỌN 8 TRANG — 06/12/2026

Tóm tắt, Từ khóa, I và II chỉ giữ tiêu đề, nội dung để trống theo ảnh user.
Bản V13 trong Downloads giữ nguyên nội dung trước khi để trống.
Tên bài: Kết hợp đặc trưng thị giác và prompt đối tượng–quan hệ có ràng buộc vùng trong chú thích ảnh.
Tác giả/đơn vị/email/PDFauthor tiếp tục để trống.

MỤC III
3.1. Kiến trúc tổng quan và biểu diễn thị giác.
3.2. Xây dựng ngân hàng ngữ nghĩa (M1).
3.3. Căn chỉnh thị giác–ngữ nghĩa (M2): tổng hợp ngân hàng, cosine reweighting,
     self/cross-attention, residual/LayerNorm/FFN, cổng và ba khối căn chỉnh.
3.4. Bộ thích nghi prompt có ràng buộc vùng (M3).
3.5. Giải mã và lựa chọn chú thích.
3.6. Chiến lược huấn luyện CE và beam-mean SCST.
M2 đối chiếu mã model.py và bank_layers.py của final pipeline; cổng là một
hệ số cho mỗi patch, được dùng chung cho 512 chiều.
13 công thức, 6 bảng và 4 hình: pipeline, M3, hai hình định tính.
Bỏ hai thuật toán lặp lại văn/công thức; rút nguồn34,84%, giữ đầy đủM2.
Cỡ chữ10pt và lề giữ nguyên; rút khoảng đoạn/công thức và dàn hình phù hợp.
Không thêm phụ lục M1/M2. Assets gốc vẫn giữ để dùng về sau.
Các kết quả, cấu hình và giới hạn giữ nguyên; chỉ sửa câu dẫn bảng công trình
để không nói đã phân tích ở II đang trống. Đã bỏ mọi citation và danh mục tham khảo khỏi PDF theo yêu cầu.
Nguồn lịch sử references.tex vẫn ở repo nhưng không nằm trong ZIP V16.

CHỈNH TRÊN OVERLEAF
New Project > Upload Project, chọn ZIP. Main document: main.tex.
Compiler: XeLaTeX. Nội dung: main.tex; bảng: table_*.tex;
kiểu trình bày: journal-layout.sty. Nguồn UTF-8.
Local: tectonic main.tex hoặc xelatex main.tex hai lần; không pdfLaTeX.

FONT VÀ HÌNH
PDF dùng Cambria cài trên máy; ZIP không chứa font Microsoft.
Có fallback TeX Gyre Termes; đổi font có thể đổi phân trang.
Nếu có quyền sử dụng, thêm fonts/cambria.ttc, cambriab.ttf, cambriai.ttf,
cambriaz.ttf theo journal-layout.sty. Sơ đồ tổng quan ở figures/pipeline.pdf,
có SVG/draw.io để chỉnh sửa. Caption định tính giữ nguyên từ kết quả đã lưu.

KIỂM TRA VÀ BẰNG CHỨNG
CHECKS.json ghi kiểm tra nguồn/bất biến/PDF và duyệt đủ 8 trang.
EVIDENCE_MANIFEST.json lưu nguồn kết quả; LITERATURE_COMPARISON.json lưu
nguồn công bố; LAYOUT_AUDIT.json ghi cấu trúc và các phần đang để trống.
THINH_REFERENCES.json và INTRODUCTION_CITATION.json giữ bằng chứng nguồn
đã kiểm trước đó. Không chạy model/Torch/scorer/Java/Kaggle.
DELIVERY.json ở repo, không nằm trong ZIP để tránh hash tự tham chiếu.
Đây là bản đang biên soạn, chưa phải bản nộp hoàn chỉnh.
