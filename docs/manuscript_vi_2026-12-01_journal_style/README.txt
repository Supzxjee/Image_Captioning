BẢN THẢO LATEX V17 — CHỈNH VĂN PHONG VÀ GIẢM CÔNG THỨC — 06/12/2026

Tên bài: Kết hợp đặc trưng thị giác và prompt đối tượng–quan hệ có ràng buộc
vùng trong chú thích ảnh.
Tóm tắt, Từ khóa, I và II để trống theo yêu cầu. Tác giả/đơn vị/email cũng
để trống. PDF không hiển thị citation hoặc danh mục tài liệu tham khảo.

V17 viết lại toàn phần phương pháp, phân tích kết quả và chú thích hình/bảng:
mô tả cụ thể các véc-tơ, ma trận và phép xử lý; định nghĩa các thuật ngữ cần
thiết; bỏ câu ghi chú, cách liệt kê bằng dấu gạch chéo và mũi tên.
M1/M2/M3 vẫn tách riêng. M2 giữ đủ phép tạo véc-tơ đại diện bằng trọng số học,
điều chỉnh theo tương đồng cosine, chú ý nội bộ/chú ý chéo, FFN, kết nối dư,
LayerNorm, cổng từng patch và ba khối tạo hai bộ nhớ đối tượng/quan hệ.

Theo chỉ đạo mới, chỉ giữ sáu công thức đánh số:
1. Tổng hợp các véc-tơ ngữ nghĩa.
2. Điều chỉnh các véc-tơ đại diện theo ảnh.
3. Tạo slot đối tượng và quan hệ.
4. Cập nhật hai bộ nhớ bằng chú ý có mặt nạ.
5. Điểm nhất quán đối tượng và lựa chọn chú thích cuối.
6. Mục tiêu huấn luyện beam SCST.
Các phép chiếu, khối Transformer chuẩn, cổng và CE được mô tả bằng văn xuôi
với ký hiệu cần thiết. Không có bảng thuật toán.

PDF tám trang; font Cambria10pt và lề không đổi. Sáu bảng giữ nguyên mọi giá
trị và vị trí tô đậm. Bốn hình, tám chú thích tiếng Anh và các giới hạn thực
nghiệm được giữ. Bản V16 trong Downloads không thay đổi.
CHECKS.json ghi kiểm tra nguồn/toán/số liệu/PDF và duyệt đủ tám trang.
EVIDENCE_MANIFEST.json, LITERATURE_COMPARISON.json giữ nguồn bằng chứng;
LAYOUT_AUDIT.json ghi cấu trúc. Không chạy model/Torch/scorer/Java/Kaggle.

CHỈNH LATEX
Overleaf: New Project > Upload Project, chọn ZIP; main document: main.tex;
compiler: XeLaTeX. Nội dung ở main.tex, sáu bảng ở table_*.tex, kiểu trình
bày ở journal-layout.sty. Nguồn UTF-8. Local dùng Tectonic hoặc XeLaTeX.
ZIP không chứa font Microsoft. Fallback TeX Gyre Termes có thể đổi phân trang.
Sơ đồ tổng quan figures/pipeline.pdf có SVG/draw.io để chỉnh; M3 là hình PNG.
Nguồn tham khảo lịch sử references.tex vẫn ở repo, không nằm trong ZIP này.
DELIVERY.json ở repo, không đóng gói để tránh hash tự tham chiếu.
