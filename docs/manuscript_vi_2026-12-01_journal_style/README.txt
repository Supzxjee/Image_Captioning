BẢN THẢO LATEX V13 — TRÍCH DẪN CÂU ĐỊNH NGHĨA — 06/12/2026

Khối tác giả, đơn vị và email được để trống theo yêu cầu, sẽ bổ sung ở bản cuối.
PDFauthor cũng để trống; nhãn đầu trang đầu đã bỏ. Để thêm thông tin sau này,
chỉnh PaperAuthors, PaperAffiliation, PaperEmail trong main.tex và PDFauthor.
Tên bài: Chú thích ảnh bằng căn chỉnh prompt đối tượng–quan hệ theo vùng và xếp hạng lại.

Nội dung theo paper layout.docx và yêu cầu bảng công trình công bố tại4.1:
I. Giới thiệu với bốn đóng góp (hai thiết kế/tích hợp và hai nhóm thực nghiệm).
II. Công trình liên quan:5đoạn văn xuôi theo hướng nghiên cứu, gồm các phương pháp ở4.1.
III. M1/M2, M3 prompt gắn vùng, decoder, CE/beam SCST và rerank; hai thuật toán.
IV. Thiết lập;4.1 định lượng;4.2 định tính;4.3 ablation/seed;4.4 chi phí;4.5 giới hạn.
V. Kết luận;VI. Tài liệu tham khảo.

V7 học mạch diễn đạt từ các phần mở đầu, phương pháp và kết quả của khóa luận
Nguyễn Trung Tính: vấn đề → vai trò thành phần → cơ chế → đầu ra; câu hỏi
so sánh → số liệu → ý nghĩa. Chỉ viết lại lời văn, không sao chép câu, mô hình
hoặc kết quả của tài liệu. STYLE_REFERENCE_TINH.json lưu phạm vi và nguồn.
Giữ nguyên6bảng,10công thức,2thuật toán,23nguồn, hình và8caption của V6.
V8 loại bỏ ví dụ giả định người–xe đạp và chuẩn hóa lời văn học thuật.
V9 viết MụcIII theo văn phong phương pháp nghiên cứu, rút khoảng30% lời văn
ngoài công thức/thuật toán; không giảm các thiết lập cần tái lập. Giữ hai sơ đồ
phương pháp: pipeline vàM3. Bỏ phụ lục hìnhM1/M2 khỏi PDF; assets gốc vẫn
được lưu để dùng trong luận văn. Hai hình định tính giữ nguyên.
V10 dùng đúng bài HUFLIT của Tính `1.+412.pdf` (DOI412), không phải khóa luận.
II được viết lại theo nhóm vấn đề, không chia tiểu mục hay tách mỗi bài riêng.
Khung chính I–VI giống bàiHUFLIT; giữ cách đánh số và thứ tự mụcIV theo layoutuser.
Toàn văn ngoàiII không thay đổi, ngoại trừ neo bố cục trướcIII để giữ hình pipeline
đúng vị trí. STYLE_REFERENCE_TINH.json ghi rõ nguồn đúng và lịch sử nhầm nguồn.
V11 sửa sáu góp ý: ẩn thông tin tác giả, bỏ nhãn đầu trang, đổi tiêu đề; làm rõ
quy tắc đánh giá TEST; thay cách gọi ablation ngân hàng bằng đánh giá khối căn
chỉnh ngữ nghĩa và thông tin prompt. Mô tả trực tiếp cơ chế ởI/II/III và giữ
citation liên quan; không thêm nhận định nguyên bản cho các toán tử nền.
V12 dùng tóm tắt rút gọn của người dùng, chỉ giữCIDEr132,85/CHAIRs4,04%,
gộp câu kết trùng ý và ghi học tăng cường dựa trênbeamsearch đúng biến thểđãchạy.
Hai công trình cóNguyễnVănThịnh được bổ sung ởII:OD-VR-Cap2024 vàRGTranCNet2026.
THINH_REFERENCES.json ghiDOI,primaryPDF/CrossrefSHA,phạmvi mệnhđề và chênhlệch
nămRGTranCNet(online2025,finalissue2026). Danhmục25nguồn đánh sốlại theo citeđầu.
Giữ font thamkhảo9pt,giãndòng9,6pt,itemsep0 đểkhôngtràn mộtmục sangtranglẻ.
Không đónggói toàn văn hai bài thamkhảo trongZIP; khôngthêm điểm so sánh mới.
V13 thêm nguồn tổng quanAl-Malla/Hamdoun/Ghneim2026 ởcuốicâuđịnhnghĩamởđầuI.
Câu văn vànội dungkhác giữnguyên.26tài liệuđánh sốlạitheociteđầu; hai bàiThịnh
vẫntrongII. INTRODUCTION_CITATION.json ghi nguồn vàphạmvi mệnhđề hỗtrợ.
Giữfontthamkhảo9pt,giãndòng9,4ptđể26nguồn khôngtràntranglẻ.
Các giới hạn được giữ đầy đủ; bản PDF/ZIP V6–V12 không sửa.

Bảng table_rerank.tex — D/DC/DCO cùng5000TEST×5beams, nguồn mô hình
v202 và kết quả chấm v223. Không tuning TEST, không train hoặc chạy scorer mới.
D/DCO METEOR/SPICE được dùng lại có ghi nguồn; DC chấm mới đủ8metric.
Không có kết quả RCA/B32. Không nhận đã chứng minh riêng mặt nạ M3 hoặc
độ chính xác hành động/quan hệ. CE, bootstrap, ba seed và SCST giữ đúng phạm vi.
EVIDENCE_MANIFEST.json lưu nguồn nội bộ; LITERATURE_COMPARISON.json lưu
nguồn công bố; CHECKS.json và LAYOUT_AUDIT.json ghi kiểm tra và cấu trúc.

CHỈNH TRÊN OVERLEAF
1. New Project > Upload Project, chọn ZIP này.
2. Main document: main.tex. Compiler: XeLaTeX. Recompile.
3. Nội dung: main.tex; sáu bảng: table_*.tex; tài liệu: references.tex;
   kiểu trình bày: journal-layout.sty. Nguồn UTF-8.
4. Local: tectonic main.tex hoặc xelatex main.tex hai lần; không pdfLaTeX.

FONT VÀ HÌNH
PDF dùng Cambria cài trên máy. ZIP không chứa font Microsoft.
Nguồn có fallback TeX Gyre Termes; đổi font có thể đổi phân trang.
Nếu có quyền sử dụng, có thể thêm fonts/cambria.ttc, cambriab.ttf,
cambriai.ttf, cambriaz.ttf theo hướng dẫn trong journal-layout.sty.
figures/pipeline.pdf là hình tổng quan vector; có SVG/draw.io để chỉnh.
M3 giữ ở thân bài; M1/M2 trong phụ lục; ảnh định tính giữ caption gốc.

Đây là bản thảo hoàn thiện nội dung để tác giả/thầy rà soát. Không tự nhận
đã đáp ứng template/quy định nộp bài hiện hành của một tạp chí cụ thể.
FLOPs và độ trễ end-to-end có kiểm soát chưa đo; không bổ sung số ước lượng.
Giữ nguyên các bản PDF/ZIP đã giao trước V7.
