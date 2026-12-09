"""Follow the revised outline; all experiment numbers are reused, not generated."""
from pathlib import Path
import re,json,hashlib
P=Path(__file__).resolve().parent;OLD=P.parent/'manuscript_vi_2026-12-09_revision_v19'
s=(OLD/'main.tex').read_text(encoding='utf-8');edits=[]
def replace(a,b):
    global s
    assert a in s,a[:70]
    s=s.replace(a,b,1);edits.append(a[:70])
def paragraph(start,new):
    a=s.index(start);b=s.find('\n\n',a)
    replace(s[a:b if b>=0 else len(s)],new)

# Preserve the layout's native paragraph spacing for the fuller article.
replace(r'\setlength{\parskip}{3pt}',r'\setlength{\parskip}{5pt}')
intro=r'''\section{Giới thiệu}
Chú thích ảnh là bài toán sinh mô tả bằng ngôn ngữ tự nhiên từ nội dung thị giác, phục vụ tiếp cận thông tin, tìm kiếm và quản lý dữ liệu đa phương tiện~\cite{caption_survey}. Một mô tả hữu ích cần đồng thời diễn đạt nội dung chính và phản ánh đúng những gì xuất hiện trong ảnh. Trong thực tế, câu sinh ra có thể đúng về chủ đề nhưng chứa một danh từ không có bằng chứng thị giác. Hiện tượng ảo giác đối tượng này làm giảm độ tin cậy của hệ thống, nhất là khi người dùng dựa vào chú thích để hiểu một ảnh mà họ không trực tiếp quan sát~\cite{chair}.

Transformer~\cite{transformer,m2transformer} cung cấp cơ chế chú ý để kết hợp các vị trí ảnh với phần câu đã sinh. CLIP~\cite{clip} bổ sung biểu diễn ảnh–văn bản từ tiền huấn luyện quy mô lớn. Barraco và cộng sự~\cite{barraco} cho thấy đặc trưng CLIP kết hợp Transformer đã tạo thành một mốc đối chiếu mạnh. Do đó, việc phát triển mô hình không chỉ đặt ở nâng điểm tương đồng với chú thích tham chiếu, mà còn ở cách khai thác thông tin bổ sung để mô tả trung thực hơn khi đặc trưng thị giác và kiến thức ngôn ngữ chưa hoàn toàn thống nhất.

Prompt và truy xuất là các hướng phổ biến để đưa ngữ nghĩa vào mô hình. SmallCap~\cite{smallcap} dùng chú thích truy hồi làm prompt cho mô hình ngôn ngữ; ViPCap~\cite{vipcap} chuyển ngữ nghĩa truy hồi thành prompt thị giác. RORPCap~\cite{rorpcap} tổ chức thông tin theo các từ chỉ đối tượng và quan hệ, còn RACap~\cite{racap} khai thác cấu trúc quan hệ trong văn bản truy hồi. Ở hướng cải thiện biểu diễn ảnh, OSIC~\cite{osic} nghiên cứu kiến trúc chú thích một giai đoạn và VRST~\cite{vrst} chú trọng quan hệ không gian. Những kết quả này cho thấy lợi ích của thông tin bổ sung, đồng thời đặt ra yêu cầu liên kết thông tin đó với các vùng ảnh phù hợp.

Đối với ảo giác đối tượng, Rohrbach và cộng sự~\cite{chair} đưa ra CHAIR để đánh giá ở mức câu và mức lần nhắc. Biten và cộng sự~\cite{biten} khảo sát thiên lệch đồng xuất hiện; Dai và cộng sự~\cite{dai} phân tích vai trò của biểu diễn thị giác và căn chỉnh ảnh–văn bản. TLC~\cite{tlc} dùng độ tin cậy mức token để hỗ trợ lựa chọn câu, trong khi MOCHa~\cite{mocha} kết hợp nhiều mục tiêu nhằm cân bằng tính trung thực với lượng nội dung mô tả. Các nghiên cứu này cho thấy điểm chất lượng câu và mức ảo giác cần được xem xét đồng thời.

Bài báo nghiên cứu cơ chế kết hợp đặc trưng CLIP với prompt đối tượng–quan hệ có ràng buộc vùng. Một nguồn ngữ nghĩa toàn cục được xây dựng từ chú thích TRAIN; thông tin riêng của từng ảnh được tổ chức thành các slot chứa véc-tơ prompt, đặc trưng ROI và hình học. Chú ý chéo có mặt nạ giới hạn các patch được cập nhật từ từng slot. Hai bộ nhớ đối tượng và quan hệ sau cập nhật được đưa vào Transformer Decoder để sinh các chú thích ứng viên.

Ở đầu ra, hệ thống kết hợp điểm decoder, độ phù hợp ảnh–văn bản và tính nhất quán đối tượng để lựa chọn một trong năm câu. Cơ chế này được phân tích trên cùng các ứng viên để làm rõ ảnh hưởng của từng tín hiệu. Đồng thời, số đối tượng được nhắc và recall được theo dõi cùng CHAIR nhằm phân biệt mức giảm lỗi với việc mô hình chỉ mô tả ít đối tượng hơn. Toàn bộ thực nghiệm nội bộ sử dụng đặc trưng CLIP ViT-B/16, cùng bộ chia dữ liệu và quy tắc đánh giá.

Ba đóng góp chính của nghiên cứu gồm:
\begin{itemize}\setlength{\itemsep}{2pt}
\item Xây dựng cơ chế kết hợp prompt đối tượng–quan hệ, đặc trưng ROI và hình học thành slot; dùng mặt nạ vùng để định hướng cập nhật hai bộ nhớ thị giác trước giải mã.
\item Đề xuất cơ chế lựa chọn chú thích dựa trên điểm decoder, ảnh–văn bản và nhất quán đối tượng; khảo sát sự đánh đổi giữa chất lượng câu, ảo giác và độ bao phủ trên cùng tập ứng viên.
\item Đánh giá hệ thống trên MS COCO bằng đối chứng cùng cấu trúc decoder, ablation M2/M3 và nội dung prompt, bảy tổ hợp rerank, khảo sát trọng số, nhiều seed của mô hình đầy đủ và kiểm định ghép cặp theo ảnh.
\end{itemize}
Phần II trình bày công trình liên quan; Phần III mô tả phương pháp; Phần IV báo cáo thiết lập, kết quả và các thí nghiệm thành phần; Phần V kết luận và nêu hướng phát triển.

'''
a=s.index(r'\section{Giới thiệu}');b=s.index(r'\section{Công trình liên quan}');replace(s[a:b],intro)
replace('Trong nghiên cứu này, đặc trưng patch CLIP được giữ cố định, còn phép chiếu, các khối kết hợp và decoder được học trên dữ liệu chú thích.',r'''Barraco và cộng sự~\cite{barraco} sử dụng Transformer encoder–decoder chiều 384 để khảo sát đặc trưng CLIP. Cấu hình ViT-B/16 đạt 119,9 CIDEr sau CE và 132,7 sau SCST, tạo mốc đối chiếu cho nghiên cứu này.''')
replace('Điểm tập trung của bài báo này là cách liên kết nội dung prompt riêng ảnh với ROI và giới hạn phạm vi cập nhật đặc trưng; kết quả được khảo sát cùng các độ đo ảo giác, bên cạnh các độ đo chất lượng câu.','Trong hệ thống hiện tại, đặc trưng CLIP được giữ cố định, còn phép chiếu, các khối kết hợp và decoder được học trên dữ liệu chú thích. Điểm tập trung là cách đưa ngữ nghĩa riêng ảnh vào các vị trí thị giác liên kết với ROI và đánh giá tác động đối với lỗi đối tượng.')
replace('Các nghiên cứu này','Các nghiên cứu này') if False else None

# Remove subgroup section and its table; retain all source analysis in historical versions.
a=s.index(r'\paragraph{Phân tích theo giao ảnh detector.}');b=s.index(r'\subsubsection{Kết quả định tính}',a);replace(s[a:b],'')
a=s.index(r'\begin{samepage}'+'\n'+r'\paragraph{Thảo luận và giới hạn.}');b=s.index(r'\subsection{Đánh giá ảnh hưởng của các thành phần}',a);replace(s[a:b],'')
paragraph('YOLOv8m dùng trọng số COCO',r'YOLOv8m sử dụng trọng số huấn luyện sẵn trên COCO train2017 và được giữ cố định trong toàn bộ thực nghiệm~\cite{yolo}.')
paragraph('Các cấu hình CE dùng cùng decoder',r'''Mô hình cơ sở (Baseline) được tạo bằng cách bỏ M2 và M3, giữ phép chiếu thị giác cùng decoder hai nhánh; cả hai nhánh truy cập bộ nhớ $V$. Cấu hình M2 bổ sung ngữ nghĩa danh từ–động từ; Full tiếp tục bổ sung M3 với prompt và liên kết ROI. Cả ba dùng decoder ba lớp, tám head, chiều 512, FFN 2048 và dropout 0,2. Baseline đạt 119,96 CIDEr sau CE, gần mức 119,9 được công bố với CLIP ViT-B/16~\cite{barraco}; đây là đối chiếu điểm số, do cấu trúc Transformer của hai triển khai khác nhau.''')
paragraph('CE chạy 10 epoch trên',r'''Các thực nghiệm nội bộ đều dùng CLIP ViT-B/16 cho đặc trưng ảnh và văn bản. CE chạy 10 epoch trên 566.747 cặp ảnh–chú thích mỗi epoch, dùng Adam và kích thước lô toàn cục 32 trên hai GPU Tesla T4, DDP qua Accelerate và FP32. Tốc độ học tăng từ $8\times10^{-6}$ lên $10^{-4}$ trong epoch đầu, sau đó giảm theo cosine về $10^{-5}$. Checkpoint là epoch có CIDEr VALID cao nhất; nếu bằng nhau, giữ epoch sớm hơn. Đặc trưng ảnh được lưu FP16 và chuyển sang FP32 khi đọc. Ablation zero-text giữ M3, ROI và hình học, đặt embedding prompt bằng 0 khi học và đánh giá.''')
replace('Trong phân tích nhóm 593/4.407, CIDEr giữ IDF TEST5000; CHAIRi được tính từ tỷ số tổng số lần nhắc.','Khi bootstrap, CIDEr giữ IDF TEST5000; CHAIRi được tính từ tỷ số tổng số lần nhắc.')
replace('Các mô hình cơ sở','Các mô hình cơ sở') if False else None
paragraph('Sau CE, cấu hình đề xuất đạt',r'''Bảng~\ref{tab:published} đối chiếu các phương pháp theo hai giai đoạn tối ưu. Sau CE, Full đạt 121,64 CIDEr; khi thêm rerank, trung bình ba seed đạt $124{,}88\pm0{,}46$. Giá trị trung bình này cao hơn các mức công bố của ViPCap (122,9), RACap (123,0) và OSIC (124,2), gần mức 125,0 của VRST. Hàng rerank được ghi riêng vì sử dụng thêm CLIP và YOLO khi lựa chọn đầu ra. SmallCap, ViPCap và RACap lần lượt có 7,0, 14,0 và 10,8 triệu tham số học; Full có 53,18 triệu, còn RORPCap báo cáo 116 triệu.''')
paragraph('Sau hai epoch SCST, Full đạt',r'''Sau SCST, mốc Transformer với CLIP ViT-B/16 của Barraco và cộng sự đạt 132,7 CIDEr~\cite{barraco}; Full đạt 132,55 trước và 132,85 sau rerank. OSIC và VRST báo cáo 137,2 và 138,9. Các hàng này khác kiến trúc và lịch tối ưu; phân tích tiếp theo tập trung vào thay đổi đầu ra của cùng hệ thống.''')
replace(r'\input{valid_panel.tex}',r'\input{table_weights.tex}')
paragraph('Bài báo trình bày mô hình chú thích ảnh kết hợp',r'''Bài báo trình bày mô hình chú thích ảnh kết hợp đặc trưng CLIP ViT-B/16, ngữ nghĩa danh từ–động từ và prompt đối tượng–quan hệ gắn vùng. Các slot kết hợp thông tin chữ, ROI và hình học được đưa vào hai bộ nhớ thị giác bằng chú ý chéo có mặt nạ. Trên cùng seed 42 sau CE, Full đạt 121,64 CIDEr và CHAIRs 3,96\%, so với 119,96 và 5,22\% của Baseline. Bổ sung M3 vào M2 giảm CHAIRs từ 4,70\% xuống 3,96\%, trong khi recall đối tượng được duy trì.''')
paragraph('Kết quả thực nghiệm cho thấy mô hình giảm',r'''SCST nâng CIDEr của Full seed 43 từ 121,98 lên 132,55, đồng thời CHAIRs tăng từ 4,06\% lên 5,42\%. Rerank đưa kết quả cuối lên 132,85 CIDEr và giảm CHAIRs xuống 4,04\%. Bảy chính sách lựa chọn và khảo sát trọng số cho thấy tín hiệu đối tượng bổ sung thông tin ngoài điểm decoder và CLIP; việc kết hợp các tín hiệu cần xét đồng thời chất lượng, ảo giác và độ bao phủ.''')
needle=r'\FloatBarrier\input{references.tex}'
conclusion=r'''\paragraph{Giới hạn.}
YOLOv8m đã được huấn luyện trên một phần ảnh có trong TEST, nên chất lượng phát hiện có thể thuận lợi hơn so với dữ liệu hoàn toàn mới. Các ablation kiến trúc hiện có một seed và chưa tách riêng mặt nạ khỏi chữ và hình học; đối chứng Baseline sau SCST cùng seed và nhiều seed cho các nhánh còn được hoàn thiện. CHAIR chủ yếu đánh giá 80 lớp đối tượng COCO, còn các ví dụ định tính được chọn có chủ đích. Thực nghiệm SCST mới chạy hai epoch, vì vậy kết quả phản ánh giai đoạn tối ưu đã thực hiện.

Hướng phát triển tiếp theo là hoàn thiện các đối chứng cùng seed, kiểm tra riêng liên kết prompt–vùng và mở rộng tiêu chí sang thuộc tính, hành động và quan hệ. Đồng thời, đánh giá trên dữ liệu ngoài COCO và đo chi phí đầu cuối sẽ làm rõ phạm vi áp dụng của cơ chế đề xuất.

'''
replace(needle,conclusion+needle)
s=s.replace('Bài báo kết hợp độ đo CHAIR, độ bao phủ và phân tích theo giao ảnh detector để khảo sát đồng thời tính trung thực và lượng nội dung được mô tả.','Độ đo CHAIR được kết hợp với độ bao phủ để khảo sát đồng thời tính trung thực và lượng nội dung được mô tả.')
(P/'main.tex').write_text(s,encoding='utf-8')

# Table 1: verified frozen-backbone results; 86.2M is NOT a trainable-captioner count.
t=(OLD/'table_published.tex').read_text(encoding='utf-8')
ce=r'\shortstack[l]{Transformer + CLIP\\ViT-B/16~\cite{barraco}} & 2022 & – & 37,2 & 28,4 & 119,9 & 21,3 & – \\'+'\n'
sc=r'\shortstack[l]{Transformer + CLIP\\ViT-B/16~\cite{barraco}} & 2022 & – & 38,7 & 29,2 & 132,7 & 23,0 & – \\'+'\n'
t=t.replace(r'\multicolumn{8}{l}{\textit{Sau CE}} \\',r'\multicolumn{8}{l}{\textit{Sau CE}} \\'+'\n'+ce)
t=t.replace(r'\multicolumn{8}{l}{\textit{Sau tối ưu CIDEr bằng SCST}} \\',r'\multicolumn{8}{l}{\textit{Sau tối ưu CIDEr bằng SCST}} \\'+'\n'+sc)
t=t.replace('``–:','``–'+'\u2019\u2019'+':')
t=t.replace('Các hàng so sánh khác backbone và lịch tối ưu.','Các hàng so sánh khác backbone và lịch tối ưu. Rerank dùng thêm CLIP và YOLO khi suy luận. Barraco: Bảng 1 bài gốc; số 86,2M là backbone, nên không dùng làm tham số học của captioner.')
t=re.sub(r'\\par\\smallskip\\begin\{minipage\}\{\\linewidth\}.*?\\end\{minipage\}',lambda _:r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize $\theta$: triệu tham số có thể học; CHAIRs tính theo \%. Dấu – chỉ giá trị không được báo cáo. *: trung bình ba seed; CIDEr $124{,}88\pm0{,}46$, độ lệch chuẩn đầy đủ ở Bảng~\ref{tab:seeds}. RORPCap và RACap là bản arXiv năm 2025. Các công trình sử dụng backbone và lịch tối ưu khác nhau. Rerank dùng thêm CLIP và YOLO khi suy luận.\end{minipage}',t)
(P/'table_published.tex').write_text(t,encoding='utf-8')

# New numbering follows input order: components=3, policies=4, CHECK=5, seeds=6, cost=7.
panel=(OLD/'valid_panel.tex').read_text(encoding='utf-8')
body=panel[panel.index(r'\begin{tabular}'):panel.index(r'\end{tabular}')+len(r'\end{tabular}')]
weights=r'''\begin{table}[H]\centering\small
\caption{Kiểm tra trọng số lựa chọn trên CHECK3000.}\label{tab:weights}
'''+body+r'''
\par\smallskip\begin{minipage}{\linewidth}\footnotesize CHECK là 3.000 ảnh thuộc Karpathy VALID, tách khỏi TUNE2000. CHAIRs, CHAIRi và recall theo \%. Bộ ba trọng số được khóa trước bước CHECK của lượt xác minh này.\end{minipage}
\end{table}
'''
(P/'table_weights.tex').write_text(weights,encoding='utf-8')
for name in ['table_overlap.tex','valid_panel.tex']:
    f=P/name
    if f.exists():f.unlink()

# Add the primary reference and reorder bibliography by first citation.
rt=(OLD/'references.tex').read_text(encoding='utf-8')
refs={m.group(1):m.group(2).strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',rt,re.S)}
refs['barraco']=r'M. Barraco, M. Cornia, S. Cascianelli, L. Baraldi và R. Cucchiara. The Unreasonable Effectiveness of CLIP Features for Image Captioning: An Experimental Analysis. \emph{CVPR Workshops}, 2022, tr. 4661--4669. \url{https://doi.org/10.1109/CVPRW56347.2022.00512}.'
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:'' if m.group(1)=='references.tex' else (P/m.group(1)).read_text(encoding='utf-8'),s)
keys=[]
for group in re.findall(r'\\cite\{([^}]+)\}',expanded):
    for k in group.split(','):
        if k not in keys:keys.append(k)
(P/'references.tex').write_text(r'\renewcommand{\refname}{VI. TÀI LIỆU THAM KHẢO}'+'\n'+r'\begin{thebibliography}{99}\fontsize{9}{10}\selectfont\raggedright\setlength{\itemsep}{1pt}'+'\n'+'\n'.join(r'\bibitem{'+k+'} '+refs[k] for k in keys)+'\n'+r'\end{thebibliography}'+'\n',encoding='utf-8')
record=dict(version=20,source_v19_sha256=hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest(),changes=edits,
    barraco=dict(title='The Unreasonable Effectiveness of CLIP Features for Image Captioning: An Experimental Analysis',year=2022,
       source='https://openaccess.thecvf.com/content/CVPR2022W/MULA/papers/Barraco_The_Unreasonable_Effectiveness_of_CLIP_Features_for_Image_Captioning_An_CVPRW_2022_paper.pdf',
       pdf_sha256='7dd198823cbaa45ab3a047c83b6df1e25eeb3221ebda33ad0f74880b3711efa4',table=1,pdf_page=4,
       CE=dict(BLEU4=37.2,METEOR=28.4,ROUGE_L=57.5,CIDEr=119.9,SPICE=21.3),SCST=dict(BLEU4=38.7,METEOR=29.2,ROUGE_L=58.8,CIDEr=132.7,SPICE=23.),
       reported_86_2M='visual backbone, not captioner trainable total',trainable_parameters=None,
       architecture='encoder3 + decoder3; dim384; six heads; differs from internal parallel decoder512',
       verified_primary_pdf_text_and_visual=True),model_or_scorer_executed=False)
(P/'V20_CHANGES.json').write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(P/'MISSING_RESULTS.md').write_text('''# Số liệu còn chờ\n\nGFLOPs và các chi phí chưa có số đo giữ dấu – trong Bảng7; notebookCPU fvcore v19 đã được giao, chưa có reviewkếtquả. Các kết quả Baseline SCST43 và ba seedTESTBaseline/M2 chưa đưa vào bảng do còn thiếu; trạng thái được ghi trong giới hạn. Zero-textcoverage và tham số học không báo cáo của công trình so sánh ghi –.\n\nKhông có thử nghiệm nhóm detector trong bản V20; phân tích lịch sử được giữ nguyên ở repo/v18/v19. Chưa chạy model/scorer để tạo số mới.\n''',encoding='utf-8')
(P/'README.txt').write_text('V20 theo dàn ý cập nhật ngày09/12: toàn bộ thử nghiệm nội bộ CLIPB16; bỏ phân nhóm detector; thêm Barraco2022; bảy bảng được sắp theo dàn ý. Biên dịch main.tex bằng XeLaTeX/Tectonic, giữ tables và figures. Kết quả chưa có xem MISSING_RESULTS.md. Tác giả chưa điền.\n',encoding='utf-8')
print('Rewritten V20; references',len(keys),'numbered tables',len(list(P.glob('table_*.tex'))))
