"""Editorial naming only; preserved v21 remains the immutable evidence baseline."""
from pathlib import Path
import hashlib,json,re
P=Path(__file__).resolve().parent;OLD=P.parent/'manuscript_vi_2026-12-09_outline_v21'
s=(OLD/'main.tex').read_text(encoding='utf8')
title='Kết hợp đặc trưng thị giác và prompt đối tượng–quan hệ có ràng buộc vùng trong chú thích ảnh'
s=s.replace(title,'RCP-Cap: kết hợp đặc trưng thị giác và prompt đối tượng–quan hệ có ràng buộc vùng trong chú thích ảnh')
s=s.replace('ĐẶC TRƯNG THỊ GIÁC VÀ PROMPT ĐỐI TƯỢNG–QUAN HỆ CÓ RÀNG BUỘC VÙNG','RCP-CAP: PROMPT ĐỐI TƯỢNG–QUAN HỆ CÓ RÀNG BUỘC VÙNG')
s=s.replace('Bài báo trình bày phương pháp kết hợp','Bài báo đề xuất RCP-Cap, phương pháp kết hợp',1)
s=s.replace('Prompt và truy xuất là các hướng phổ biến để đưa ngữ nghĩa vào mô hình.','Nghiên cứu đề xuất Region-Constrained Prompt Captioner (RCP-Cap), mô hình kết hợp thông tin thị giác và prompt đối tượng–quan hệ có ràng buộc vùng. Prompt và truy xuất là các hướng phổ biến để đưa ngữ nghĩa vào mô hình.')
s=s.replace('Bài báo nghiên cứu cơ chế kết hợp đặc trưng CLIP với prompt đối tượng–quan hệ có ràng buộc vùng.','RCP-Cap kết hợp đặc trưng CLIP với prompt đối tượng–quan hệ có ràng buộc vùng.')
s=s.replace('Xây dựng cơ chế kết hợp prompt đối tượng–quan hệ, đặc trưng ROI và hình học thành slot;','Xây dựng RCP-Cap với cơ chế kết hợp prompt đối tượng–quan hệ, đặc trưng ROI và hình học thành slot;')
s=s.replace('Đề xuất cơ chế lựa chọn chú thích dựa trên điểm decoder, ảnh–văn bản và nhất quán đối tượng;','Đề xuất cơ chế xếp hạng lại cho RCP-Cap dựa trên điểm decoder, ảnh–văn bản và nhất quán đối tượng;')
s=s.replace('Đánh giá hệ thống trên MS COCO','Đánh giá RCP-Cap trên MS COCO')
s=s.replace('Mô hình sinh chú thích $y=',r'Hình~\ref{fig:pipeline} trình bày kiến trúc RCP-Cap. Mô hình sinh chú thích $y=',1)
s=s.replace('Kiến trúc tổng thể. M1 xây dựng','Kiến trúc RCP-Cap. M1 xây dựng')
s=s.replace('Bộ thích nghi prompt có ràng buộc vùng. Đặc trưng vùng','Bộ thích nghi prompt có ràng buộc vùng (M3) của RCP-Cap. Đặc trưng vùng')
s=s.replace(r'\subsection{Giải mã và lựa chọn chú thích}',r'\subsection{Giải mã và xếp hạng lại chú thích}')
needle='Beam search ở chế độ đánh giá sinh năm ứng viên, mỗi câu có tối đa 20 token mới kể cả EOS.'
assert needle in s
s=s.replace(needle,'Bước lựa chọn đầu ra của RCP-Cap được thực hiện bằng xếp hạng lại (XHL). Ba tín hiệu gồm điểm decoder $D_k$, độ phù hợp ảnh–văn bản $C_k$ và tính nhất quán đối tượng $O_k$ của ứng viên thứ $k$. '+needle)

# Preserve SCST's generic reward baseline; rename only configuration labels.
s=s.replace('Mô hình cơ sở (Baseline)','Mô hình cơ sở').replace('Baseline','mô hình cơ sở').replace('baseline CE','mô hình cơ sở sau CE')
s=re.sub(r'\bFull\b','RCP-Cap',s)
s=s.replace(r'\newcommand{\full}{mô hình đầy đủ}',r'\newcommand{\full}{RCP-Cap}')
s=s.replace(r'\newcommand{\rr}{reranking}',r'\newcommand{\rr}{XHL}')
# Avoid changing labels and filenames such as eq:rerank / table_rerank.tex.
s=re.sub(r'(?<![:_A-Za-z])rerank(?:ing)?(?![A-Za-z_])','XHL',s)
s=re.sub(r'\bRerank\b','XHL',s)
s=s.replace('zero-text','RCP-Cap với prompt bằng 0')
s=s.replace('M2: \\emph','Cơ sở + M2: \\emph')
s=s.replace('Top 1: \\emph','RCP-Cap: \\emph')
s=s.replace('XHL: \\emph','RCP-Cap + XHL: \\emph')
s=s.replace('Hai kết quả trái chiều khi bổ sung M3.','Hai kết quả trái chiều của RCP-Cap khi bổ sung M3.')
s=s.replace('Xếp hạng lại lựa chọn giữa các ứng viên của cùng checkpoint.','XHL lựa chọn giữa các ứng viên của cùng checkpoint RCP-Cap.')
start=s.index('Mô hình cơ sở được tạo bằng cách bỏ M2 và M3')
end=s.index('\n\n',start)
s=s[:start]+r'''Bốn cấu hình được sử dụng để phân tích các thành phần. \emph{Mô hình cơ sở} bỏ M2 và M3, giữ phép chiếu thị giác cùng decoder hai nhánh; cả hai nhánh truy cập bộ nhớ $V$. \emph{Cơ sở + M2} bổ sung ngữ nghĩa danh từ–động từ vào đặc trưng thị giác. \emph{RCP-Cap} bổ sung cả M2 và M3 với prompt đối tượng–quan hệ liên kết ROI. \emph{RCP-Cap với prompt bằng 0} giữ kiến trúc M3, đặc trưng ROI, hình học và mặt nạ, nhưng đặt embedding chữ của prompt bằng 0 trong huấn luyện và suy luận. Các cấu hình dùng decoder ba lớp, tám head, chiều 512, FFN 2048 và dropout 0,2. Mô hình cơ sở đạt 119,96 CIDEr sau CE, gần mức 119,9 được công bố với CLIP ViT-B/16~\cite{barraco}; đây là đối chiếu điểm số, do cấu trúc Transformer của hai triển khai khác nhau.'''+s[end:]
s=s.replace('Ablation RCP-Cap với prompt bằng 0 giữ M3, ROI và hình học, đặt embedding prompt bằng 0 khi học và khi đọc.','')
s=s.replace('Ablation RCP-Cap với prompt bằng 0 giữ M3, ROI và hình học, đặt embedding prompt bằng 0 khi học và đánh giá.','')
s=s.replace('mô hình cơ sở, M2 và RCP-Cap','mô hình cơ sở, cơ sở + M2 và RCP-Cap')
s=s.replace('mô hình cơ sở, M2, RCP-Cap với prompt bằng 0 và RCP-Cap','mô hình cơ sở, cơ sở + M2, RCP-Cap với prompt bằng 0 và RCP-Cap')
s=s.replace('so với M2','so với cấu hình cơ sở + M2').replace('So với M2','So với cấu hình cơ sở + M2')
s=s.replace('M2 cao hơn RCP-Cap','Cấu hình cơ sở + M2 cao hơn RCP-Cap')
s=s.replace('như M2,','như cấu hình cơ sở + M2,')
s=s.replace('mô hình cơ sở–RCP-Cap và M2–RCP-Cap','mô hình cơ sở–RCP-Cap và cơ sở + M2–RCP-Cap')
s=s.replace('RCP-Cap–XHL sau SCST','RCP-Cap–RCP-Cap + XHL sau SCST')
s=s.replace('Cấu hình RCP-Cap với prompt bằng 0','Cấu hình prompt bằng 0 của RCP-Cap')
s=s.replace('Bài báo trình bày mô hình chú thích ảnh kết hợp','Bài báo đề xuất RCP-Cap, mô hình chú thích ảnh kết hợp')
s=s.replace('Trong phương pháp đề xuất,','Trong RCP-Cap,').replace('Trên ba seed, phương pháp đề xuất đạt','Trên ba seed, RCP-Cap đạt')
s=s.replace('Bootstrap RCP-Cap–RCP-Cap với prompt bằng 0','Bootstrap so sánh RCP-Cap với nhánh prompt bằng 0')
s=s.replace('cùng RCP-Cap–RCP-Cap + XHL sau SCST','cùng RCP-Cap–(RCP-Cap + XHL) sau SCST')
# Capitalize sentence starts, without changing the lower-case use inside sentences.
s=re.sub(r'(^|(?<=[.!?]) )mô hình cơ sở',r'\1Mô hình cơ sở',s,flags=re.M)
(P/'main.tex').write_text(s,encoding='utf8')
for f in OLD.glob('table_*.tex'):
    text=f.read_text(encoding='utf8')
    text=text.replace('Đề xuất + rerank','RCP-Cap + XHL').replace('Đề xuất','RCP-Cap')
    text=text.replace('Full + rerank','RCP-Cap + XHL').replace('Full','RCP-Cap').replace('Baseline','Cơ sở')
    text=re.sub(r'(?<![:_A-Za-z])rerank(?![A-Za-z_])','XHL',text)
    if f.name=='table_scst.tex':
        text=text.replace(' & RCP-Cap CE &',r' & \shortstack{RCP-Cap\\CE} &').replace(r'\shortstack{RCP-Cap SCST 2\\+ XHL}',r'\shortstack{RCP-Cap\\SCST 2 + XHL}')
    if f.name=='table_ablation.tex':
        text=text.replace('Thang đo & Cơ sở & M2 & M2 + M3, zero-text & M2 + M3',r'Thang đo & Cơ sở & + M2 & \shortstack{+ M3\\(prompt bằng 0)} & + M3')
        text=text.replace('Zero-text giữ M3, ROI và hình học; đặt embedding prompt bằng 0 trong huấn luyện và suy luận.','Các cột được xây dựng trên mô hình cơ sở: + M2 bổ sung M2; cả hai cột + M3 đều bổ sung M3 trên cấu hình cơ sở + M2. Nhánh prompt bằng 0 giữ ROI, hình học và mặt nạ, chỉ đặt embedding chữ bằng 0 khi huấn luyện và suy luận.')
        text=text.replace('so với RCP-Cap','so với RCP-Cap')
    if f.name=='table_rerank.tex':
        text=text.replace('Sau CE, seed 43','RCP-Cap sau CE, seed 43').replace('Sau SCST, seed 43','RCP-Cap sau SCST, seed 43')
    if f.name=='table_cost.tex':text=text.replace('\nM2 &','\nCơ sở + M2 &')
    (P/f.name).write_text(text,encoding='utf8')
record=dict(version=22,source_v21_sha256=hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest(),name='RCP-Cap',expanded_name='Region-Constrained Prompt Captioner',reranking='xếp hạng lại (XHL)',scope='Naming/captions only; numeric results, math, English predictions and figure assets unchanged.',model_or_scorer_executed=False)
(P/'RENAMING.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
(P/'README.txt').write_text('V22: tên phương pháp RCP-Cap (Region-Constrained Prompt Captioner), bước xếp hạng lại XHL. Cấu hình: mô hình cơ sở, cơ sở + M2, RCP-Cap, RCP-Cap với prompt bằng 0. Giữ số liệu và công thức v21; tác giả để trống. Biên dịch main.tex bằng XeLaTeX/Tectonic, giữ các file .sty/.tex và figures. Font Cambria nếu có sẵn, TeX Gyre Termes dự phòng; không kèm font thương mại.\n',encoding='utf8')
print('Renamed RCP-Cap and XHL across manuscript, seven tables and figure captions')
