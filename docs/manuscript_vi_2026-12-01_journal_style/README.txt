BẢN THẢO LATEX V4 — ĐÚNG LAYOUT VÀ THÊM SO SÁNH CÔNG TRÌNH — 01/12/2026

Bản viết lại theo paper layout.docx và yêu cầu bổ sung bảng tại 4.1.
I. Giới thiệu: vấn đề, nghiên cứu trước, khoảng trống, cơ chế và đóng góp.
II. Công trình liên quan: phân tích SmallCap (2023), OSIC (2024), ViPCap
(2025), VRST (2025) và các nền tảng được kế thừa.
III. Phương pháp: pipeline, M1/M2/M3, decoder, CE/SCST, hai thuật toán.
IV. Thiết lập dữ liệu/cài đặt/độ đo; 4.1 định lượng gồm bảng công bố;
4.2 định tính; 4.3 ablation/seed; 4.4 chi phí; 4.5 thảo luận/giới hạn.
V. Kết luận; VI. Tài liệu tham khảo; phụ lục sơ đồ M1/M2.

Các hàng công bố lấy từ bảng gốc, cùng Karpathy offline, một mô hình;
tách CE và tối ưu CIDEr. Không dùng online c5/c40 hoặc ensemble VRST.
Mỗi phương pháp trong bảng được đề cập ở I và phân tích ở II.
LITERATURE_COMPARISON.json lưu nguồn, bảng/trang, biến thể và số liệu.
LAYOUT_AUDIT.json đối chiếu từng yêu cầu trong layout.
Kết quả nội bộ, 10 công thức và caption định tính giữ nguyên bản v3.
Không chạy mô hình, Kaggle hay scorer mới. FLOPs chưa đo; không ước lượng
hoặc nhận đã đáp ứng thực nghiệm này. Các giới hạn seed/dung lượng/TEST
được giữ rõ. Bản này là bản thảo, chưa xác nhận theo quy định nộp bài
hiện hành của một tạp chí cụ thể; chưa có thông tin tác giả.

CHỈNH TRÊN OVERLEAF
1. New Project > Upload Project, chọn ZIP này.
2. Main document: main.tex. Compiler: XeLaTeX. Recompile.
3. Nội dung: main.tex; định dạng: journal-layout.sty;
   năm bảng: table_*.tex; tài liệu tham khảo: references.tex.
4. Điền các macro PaperAuthors, PaperAffiliation, PaperEmail ngay trước
   PaperTitleBlock. Có thể cấu hình PaperFirstHeader/PaperShortTitle.

FONT VÀ BIÊN DỊCH
PDF dùng Cambria trên Windows. ZIP không chứa font Microsoft.
Nguồn có fallback TeX Gyre Termes khi máy/Overleaf chưa có Cambria.
Nếu có quyền sử dụng, tự thêm fonts/cambria.ttc, cambriab.ttf,
cambriai.ttf, cambriaz.ttf để giữ Cambria. Đổi font có thể đổi phân trang.
Local: tectonic main.tex hoặc xelatex main.tex hai lần. Không pdfLaTeX.
Không cần Python, mô hình hoặc API để biên dịch nguồn có sẵn.

HÌNH
figures/pipeline.pdf là tổng quan vector được duyệt. PNG/SVG/draw.io
cùng tên dùng để xem/chỉnh sửa. Giữ M3 riêng và M1/M2 trong phụ lục.
EVIDENCE_MANIFEST.json lưu nguồn nội bộ; CHECKS.json lưu kiểm tra.
