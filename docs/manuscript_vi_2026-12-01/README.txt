BẢN THẢO BÀI BÁO TIẾNG VIỆT — 01/12/2026

Mở main.pdf để đọc. Bản thảo dựa trên cấu trúc của paper layout.docx;
không thay đổi file Word gốc và chưa áp dụng mẫu trình bày của một tạp chí.
Tên tác giả, đơn vị, email và thông tin tài trợ chưa được điền.

CHỈNH SỬA TRÊN OVERLEAF
1. New Project > Upload Project, chọn ZIP mã nguồn.
2. Chọn main.tex làm Main document.
3. Menu > Compiler > XeLaTeX, rồi Recompile.
4. Sửa nội dung trong main.tex, các bảng trong table_*.tex,
   tài liệu tham khảo trong references.tex và hình trong figures/.
Các bảng đã được tạo sẵn; không cần Python, mô hình hoặc dữ liệu Kaggle.

BIÊN DỊCH LOCAL
Chạy xelatex main.tex hai lần, hoặc tectonic main.tex.
Sử dụng TeX Live có fontspec, unicode-math, TeX Gyre Termes,
algorithm/algpseudocode, needspace, caption/subcaption và các gói chuẩn.
Không biên dịch bằng pdfLaTeX vì bản thảo dùng Unicode và fontspec.

NỘI DUNG
- Giới thiệu, công trình liên quan và phạm vi đóng góp.
- Phương pháp M1–M2–M3, decoder, CE, beam SCST và reranking.
- Hai thuật toán huấn luyện và suy luận.
- Bốn bảng: SCST, ablation CE, bootstrap và ba seed CE.
- Pipeline tổng thể, M3, phụ lục M1/M2 và bốn ví dụ định tính.
- Chi phí đã đo, giới hạn thực nghiệm và tài liệu tham khảo.

NGUỒN VÀ GIỚI HẠN
EVIDENCE_MANIFEST.json ghi các nguồn kết quả và SHA-256 của chúng.
Baseline SCST dùng seed 42, mô hình đầy đủ SCST dùng seed 43;
tổng tham số khác nhau. Không quy toàn bộ chênh lệch cho riêng M3.
Bootstrap theo ảnh không thay thế việc chạy nhiều seed cho mọi đối chứng.
TEST từng được sử dụng trong phát triển. CHAIR đo lỗi đối tượng,
không xác nhận toàn bộ lỗi thuộc tính, hành động hoặc quan hệ.
Các ví dụ định tính được chọn có chủ đích, không phải nghiên cứu chấm mù.
FLOPs chưa được đo; không có số liệu FLOPs tự suy đoán trong bài.

TRONG REPO
build_tables.py chỉ định dạng số từ các RESULT.json đã kiểm tra;
không chạy mô hình hoặc bộ chấm. Script cần cấu trúc repo và manifest
định tính gốc; không cần chạy script này khi biên dịch ZIP trên Overleaf.
DECISIONS.md ghi quyết định soạn bản thảo. CHECKS.json ghi kiểm tra bản giao.
