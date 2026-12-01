BẢN THẢO LATEX V3 — PIPELINE TỔNG QUAN GỌN — 01/12/2026

Bản mới tham khảo cách tổ chức và diễn giải của PDF người dùng gửi;
không sao chép toàn bộ template. Hình thức được chọn: một cột, Cambria,
tiêu đề in hoa, mục La Mã, tiểu mục A/B/C, bảng có khung và số trang
ở đầu trang. Hình tổng quan đã thay bằng bản gọn được duyệt; giữ hình M3 và phụ lục
M1/M2. Đoạn dẫn và caption đã cập nhật, số liệu/công thức giữ nguyên.
Không lấy tên tác giả, nội dung hoặc nhãn tạp chí từ bài mẫu.

CHỈNH TRÊN OVERLEAF
1. New Project > Upload Project, chọn ZIP này.
2. Main document: main.tex. Compiler: XeLaTeX. Recompile.
3. Nội dung: main.tex; định dạng: journal-layout.sty;
   bảng số liệu: table_*.tex; tài liệu tham khảo: references.tex.
4. Điền các macro PaperAuthors, PaperAffiliation, PaperEmail trong
   main.tex, ngay trước PaperTitleBlock. Có thể đổi PaperFirstHeader
   và PaperShortTitle khi có tên tạp chí/thông tin chính thức.

FONT
PDF đi kèm được biên dịch bằng Cambria có trên máy Windows.
ZIP không chứa font Microsoft. Nếu máy/Overleaf chưa có Cambria,
nguồn tự dùng TeX Gyre Termes để vẫn biên dịch được.
Muốn giữ Cambria khi biên dịch trên Overleaf, thêm thư mục fonts/
và các file font của bạn: cambria.ttc, cambriab.ttf, cambriai.ttf,
cambriaz.ttf. Bộ file có thể tìm trên máy Windows tại C:/Windows/Fonts.
Mã nguồn tự nhận thư mục fonts/. Không đổi số liệu hoặc nội dung khi
chuyển font; cách xuống dòng và số trang có thể thay đổi theo font.

BIÊN DỊCH LOCAL
Chạy tectonic main.tex hoặc xelatex main.tex hai lần.
Không dùng pdfLaTeX. Không cần mô hình, Kaggle, Python hay chạy lại
các bộ chấm. Bốn bảng đã có sẵn trong nguồn.

PHẠM VI
Bản này theo hình thức của bài tham khảo, chưa phải xác nhận tuân thủ
quy định nộp bài hiện hành của tạp chí. Khối tác giả đang để trống.
Chưa thêm tóm tắt tiếng Anh vì yêu cầu viết hiện tại là tiếng Việt.
STYLE_REFERENCE.json ghi đặc điểm mẫu; EVIDENCE_MANIFEST.json giữ
nguồn số liệu; CHECKS.json ghi kiểm tra PDF và đối chiếu nội dung.

HÌNH TỔNG QUAN
main.tex dùng figures/pipeline.pdf (vector). Các file PNG, SVG và drawio
cùng tên dùng để xem/chỉnh sửa. Nếu sửa hình, xuất lại pipeline.pdf để
LaTeX nhận phiên bản mới. Không thay đổi các hình module chi tiết.
