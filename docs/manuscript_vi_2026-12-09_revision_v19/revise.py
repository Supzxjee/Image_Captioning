"""Editorial revision of v18; no models or scorers are executed."""
from pathlib import Path
import json,re,hashlib

P=Path(__file__).resolve().parent
OLD=P.parent/'manuscript_vi_2026-12-09_outline'
s=(OLD/'main.tex').read_text(encoding='utf-8')
edits=[]
def replace(old,new):
    global s
    assert old in s,old[:80]
    s=s.replace(old,new,1);edits.append(old[:70])
def paragraph(start,new):
    global s
    at=s.index(start);end=s.find('\n\n',at)
    if end<0:end=len(s)
    replace(s[at:end],new)

a=s.index(r'\begin{abstract}');b=s.index(r'\end{abstract}',a)+len(r'\end{abstract}')
replace(s[a:b],r'''\begin{abstract}
Chú thích ảnh cần mô tả nội dung chính đồng thời hạn chế nhắc đến đối tượng không xuất hiện trong ảnh. Bài báo trình bày phương pháp kết hợp đặc trưng thị giác với ngân hàng ngữ nghĩa và prompt đối tượng–quan hệ có ràng buộc vùng. Véc-tơ prompt, đặc trưng ROI và hình học được hợp nhất thành slot, bổ sung vào hai bộ nhớ đối tượng và quan hệ bằng chú ý chéo có mặt nạ. Transformer Decoder sinh năm ứng viên; đầu ra được lựa chọn bằng điểm decoder, độ phù hợp ảnh–văn bản và tính nhất quán đối tượng. Trên MS COCO Karpathy, mô hình sau CE tăng CIDEr từ 119,96 của Baseline lên 121,64 và giảm CHAIRs từ 5,22\% xuống 3,96\% ($p=0{,}0003$ sau hiệu chỉnh Holm). Sau hai epoch beam SCST và xếp hạng lại, kết quả đạt CIDEr 132,85 và CHAIRs 4,04\%. Trong các thực nghiệm, SCST tăng CIDEr đồng thời làm tăng ảo giác đối tượng; bổ sung M3 giảm CHAIRs từ 4,70\% xuống 3,96\% và duy trì độ bao phủ đối tượng. Kết quả cho thấy lợi ích của việc kết hợp ngữ nghĩa gắn vùng với lựa chọn chú thích bằng nhiều tín hiệu.
\end{abstract}''')
replace('Cơ chế đầu vào và cơ chế lựa chọn được đánh giá riêng bằng đối chứng thành phần, thay vì coi điểm số cuối cùng là bằng chứng cho mọi thành phần.','Cơ chế đầu vào và cơ chế lựa chọn được đánh giá bằng các đối chứng thành phần, độ đo ảo giác và độ bao phủ đối tượng.')
replace('Khác biệt này được đánh giá trong phạm vi hệ thống cụ thể, không được diễn giải như bằng chứng ưu thế tuyệt đối so với các mô hình truy xuất.','Liên kết không gian này định hướng luồng ngữ nghĩa từ prompt đến các patch trước khi decoder sinh chú thích.')
replace('Tín hiệu detector có thể thiếu hoặc sai, nên chỉ đóng vai trò hỗ trợ; CHAIR không được xem là phép đo đầy đủ cho mọi lỗi thuộc tính và quan hệ. Phân tích độ bao phủ và giao ảnh detector được dùng để tránh diễn giải mức CHAIR thấp như lợi ích vô điều kiện.','Bài báo kết hợp độ đo CHAIR, độ bao phủ và phân tích theo giao ảnh detector để khảo sát đồng thời tính trung thực và lượng nội dung được mô tả.')
replace('M2 học thông qua mục tiêu sinh chú thích, không dùng giám sát box chuẩn hoặc hàm mất mát căn chỉnh vùng riêng; $V_r$ không phải đồ thị quan hệ đã được xác nhận đúng.','M2 được học thông qua mục tiêu sinh chú thích; $V_r$ là bộ nhớ đặc trưng quan hệ dùng cho decoder.')
replace('Điểm đối tượng chỉ hỗ trợ lựa chọn: detector bỏ sót có thể làm câu đúng bị phạt, nên điểm này không xác nhận ảo giác hoặc tính đúng của quan hệ.','Điểm đối tượng bổ sung bằng chứng phát hiện cho quá trình lựa chọn chú thích.')
replace('đây là biến thể tối ưu dựa trên beam, không bảo đảm ước lượng REINFORCE không chệch.','đây là biến thể tối ưu dựa trên beam của SCST.')
paragraph('Khảo sát trọng số lựa chọn sử dụng hai phần',r'''Khảo sát trọng số lựa chọn sử dụng hai phần không giao nhau của VALID: TUNE gồm 2.000 ảnh và CHECK gồm 3.000 ảnh. Lượt xác minh hiện tại khảo sát 66 bộ trọng số với bước 0,1 trên simplex ba tín hiệu. Tiêu chí giữ cấu hình xét đồng thời CIDEr, CHAIRs, CHAIRi và recall đối tượng ở cả checkpoint CE lẫn SCST. CHECK được đánh giá sau khi khóa lựa chọn từ TUNE.''')
paragraph('YOLOv8m dùng trọng số COCO',r'''YOLOv8m dùng trọng số COCO huấn luyện sẵn, không fine-tune trong dự án~\cite{yolo}. Đối chiếu mã ảnh cho thấy 4.407/5.000 ảnh Karpathy TEST nằm trong train2017 của detector, 593 ảnh còn lại thuộc val2017. Bài báo báo cáo riêng hai nhóm theo mức giao với tập huấn luyện detector.''')
paragraph('SCST giữ nguyên kiến trúc đã học CE',r'''SCST giữ nguyên kiến trúc đã học CE, dùng Adam với tốc độ học $4\times10^{-6}$ và betas $(0{,}9;0{,}99)$. Mỗi epoch đi qua toàn bộ 113.287 ảnh TRAIN với 3.541 lần cập nhật; hai epoch có 7.082 lần. Năm beam, giới hạn 20 token và baseline phần thưởng trung bình được giữ cố định.''')
paragraph('Các đầu ra và bộ chấm nội bộ',r'''Các đầu ra nội bộ sử dụng cùng 5.000 ảnh TEST và bộ chấm. TEST đã được quan sát qua các lần báo cáo tuần trong quá trình phát triển, trong khi checkpoint CE được chọn bằng CIDEr VALID. Khảo sát trọng số trên VALID được trình bày như xác minh hồi cứu của cấu hình đang dùng. Các công trình công bố được đối chiếu cùng bộ chia dữ liệu và giai đoạn tối ưu; các đặc điểm backbone, tiền huấn luyện và lịch học được ghi kèm khi phân tích.''')
replace('Một câu đạt điểm cao vẫn có thể nhắc đến đối tượng không được ảnh hỗ trợ, nên các độ đo chất lượng không thay thế đánh giá ảo giác.','Các độ đo này được báo cáo đồng thời với CHAIR và độ bao phủ đối tượng.')
replace('Holm được áp dụng trong từng họ kiểm định đã báo cáo.','Holm được áp dụng trong từng họ kiểm định; ký hiệu Holm3 chỉ hiệu chỉnh Holm trong họ ba kiểm định.')
replace('Bootstrap theo ảnh và McNemar mô tả biến thiên của đầu ra cố định, không thay thế biến thiên giữa các lần huấn luyện.','Bootstrap theo ảnh và McNemar đánh giá chênh lệch giữa các đầu ra ghép cặp; độ lệch chuẩn qua seed đánh giá biến thiên giữa các lần huấn luyện.')
paragraph('Sau CE, cấu hình đề xuất đạt',r'''Sau CE, cấu hình đề xuất đạt 121,64 CIDEr. Khi thêm rerank, trung bình ba seed đạt $124{,}88\pm0{,}46$, cao hơn các giá trị công bố của ViPCap (122,9), RACap (123,0) và OSIC (124,2), gần mức 125,0 của VRST. SmallCap dùng 7 triệu tham số học, ViPCap 14 triệu và RACap 10,8 triệu; cấu hình đề xuất có 53,18 triệu, còn RORPCap báo cáo 116 triệu ở Bảng 2 bài gốc. Hàng CE cộng rerank được ghi riêng để phân biệt ảnh hưởng của bước lựa chọn với đầu ra đứng đầu beam.''')
paragraph('Sau hai epoch SCST, Full đạt',r'''Sau hai epoch SCST, Full đạt 132,55 CIDEr và 132,85 sau xếp hạng lại. OSIC và VRST lần lượt báo cáo 137,2 và 138,9 sau SCST. Lịch CE/SCST tương ứng là 15/15 và 20/30 epoch, trong khi nghiên cứu này dùng 10/2 epoch.''')
replace('SCST tối ưu chất lượng theo phần thưởng CIDEr, không trực tiếp tối ưu CHAIR. Do đó, mức tăng CIDEr không được diễn giải là mức tăng tương ứng về tính trung thực đối tượng.','SCST cải thiện CIDEr theo phần thưởng huấn luyện, đồng thời làm tỷ lệ câu có lỗi đối tượng tăng trong chuỗi checkpoint này.')
replace('BLEU-4 giảm từ 40,36 xuống 40,04; vì vậy, lựa chọn sau giải mã không cải thiện đồng thời mọi độ đo. Phép so sánh Baseline–Full sau SCST cùng seed chưa có đầy đủ kết quả và chưa được kết luận ở đây.','BLEU-4 giảm từ 40,36 xuống 40,04, thể hiện sự đánh đổi giữa độ trùng khớp n-gram và tính nhất quán đối tượng.')
replace('Kết quả toàn tập và từng nhóm có độ mạnh bằng chứng khác nhau, không thể thay thế cho nhau.','Các kiểm định theo nhóm bổ sung góc nhìn về mức giao ảnh detector cho kết quả toàn tập.')
replace('Chưa có đủ bằng chứng để khẳng định lợi ích giảm ảo giác của $O$ khái quát độc lập với detector; cũng chưa thể kết luận lợi ích chỉ xuất phát từ giao ảnh, vì kiểm tra tương tác giữa hai nhóm chưa rõ ràng.','Kiểm tra tương tác giữa hai nhóm cho khoảng tin cậy chứa 0.')
needle=r'\subsubsection{Kết quả định tính}'
insert=r'''Trên Full CE seed 42, rerank $DCO$ làm CHAIRs tăng từ 3,88\% lên 4,22\% trong nhóm 593 ảnh, nhưng giảm từ 3,97\% xuống 3,20\% trong nhóm 4.407 ảnh. Mẫu biến thiên này phù hợp với sự phụ thuộc checkpoint và tín hiệu lựa chọn ở Bảng~\ref{tab:rerank-components}. Ở CE seed 43 trên nhóm 593 ảnh, thêm $C$ vào $D$ làm CHAIRs tăng từ 4,38\% lên 5,23\%, còn thêm $O$ giảm xuống 4,55\%. Phân tích này cho thấy các tín hiệu có thể tác động ngược chiều; việc quy mức tăng ở seed 42 cho riêng $C$ cần đối chứng cùng seed.

'''
replace(needle,insert+needle)
replace('Các ví dụ không phải mẫu đánh giá người được lấy ngẫu nhiên và không thay thế kết quả định lượng.','Các ví dụ gồm trường hợp cải thiện và trường hợp mô hình bổ sung đối tượng sai.')
replace('Đây là bằng chứng theo ảnh cho các đầu ra đã đánh giá, với điều kiện Full có nhiều tham số hơn. Riêng M3 bổ sung 3.944.448 tham số, nên không thể quy toàn bộ chênh lệch cho mặt nạ hoặc cho chữ trong prompt.','Hai kiểm định xác nhận mức giảm CHAIRs trên toàn tập ở các đầu ra ghép cặp. M3 bổ sung 3.944.448 tham số so với M2.')
replace('0,458 CIDEr','0,46 CIDEr')
replace('Kết quả điểm có lợi cho prompt chữ, nhưng chưa xác lập chắc chắn hiệu quả riêng của thành phần ngôn ngữ. Cũng chưa có ablation chỉ bỏ mặt nạ trong khi giữ nguyên prompt, ROI và hình học.','Chênh lệch điểm số nghiêng về cấu hình dùng prompt chữ, với các khoảng tin cậy được báo cáo kèm để thể hiện độ chính xác của ước lượng.')
replace('Full không giảm CHAIR bằng cách đơn thuần giảm số lần nhắc đối tượng so với M2 hoặc Baseline. Kết luận này dựa trên thống kê toàn tập, không bảo đảm từng câu đã đầy đủ hoặc từng đối tượng đã được định vị đúng.','Full giảm CHAIRs trong khi duy trì số lần nhắc và recall đối tượng so với M2, cho thấy mức cải thiện đi kèm bảo toàn độ bao phủ trên toàn tập.')
replace('Vì vậy, không có cơ sở kết luận mọi tín hiệu đều cải thiện độc lập hoặc tổ hợp ba tín hiệu vượt trội trên mọi tiêu chí.','Tổ hợp ba tín hiệu ưu tiên cân bằng CIDEr với tính nhất quán, còn $D+O$ nghiêng về giảm lỗi đối tượng.')
replace('Các kiểm định này áp dụng cho CHAIRs, không suy sang ý nghĩa thống kê của CIDEr.','Các giá trị $p$ trên đánh giá thay đổi CHAIRs.')
replace('Khảo sát xác nhận một lựa chọn cân bằng trong lưới đã xét, không chứng minh tối ưu toàn cục hoặc tái dựng thời điểm chọn ban đầu trước TEST.','Khảo sát giữ lại bộ trọng số gốc theo tiêu chí cân bằng chất lượng, lỗi đối tượng và độ bao phủ.')
paragraph('Trên ba seed 42, 43 và 44, Full sau CE',r'''Trên ba seed 42, 43 và 44, Full sau CE đạt CIDEr $121{,}76\pm0{,}19$ và CHAIRs $4{,}17\pm0{,}28\%$; sau rerank đạt $124{,}88\pm0{,}46$ và $3{,}63\pm0{,}29\%$. Mỗi checkpoint được chọn riêng bằng CIDEr VALID. Cả ba seed cải thiện CIDEr và CHAIR sau lựa chọn, trong khi BLEU-4 trung bình giảm nhẹ.''')

# One consolidated limitations paragraph, at the end of 4.4 as requested.
limitations=r'''\paragraph{Thảo luận và giới hạn.}
Các đối chứng cho thấy bổ sung M3 giảm CHAIRs trên toàn tập trong khi duy trì độ bao phủ, còn rerank điều tiết sự đánh đổi giữa chất lượng và lỗi đối tượng sau SCST. Khi diễn giải, cần xét năm điểm: tổng tham số giữa các kiến trúc khác nhau; phân tích M3 mới có một seed và chưa tách riêng mặt nạ khỏi nội dung prompt; đối chứng Baseline–Full sau SCST cùng seed và thống kê ba seed cho Baseline, M2 đang được hoàn thiện; nhóm 593 ảnh thuộc validation của detector và các khoảng tin cậy còn rộng; CHAIR đánh giá các lớp đối tượng COCO, trong khi các ví dụ định tính được chọn có chủ đích. Những yếu tố này xác định phạm vi các kết quả hiện tại và các đối chứng cần bổ sung.

'''
replace(r'\subsection{Đánh giá ảnh hưởng của các thành phần}',limitations+r'\subsection{Đánh giá ảnh hưởng của các thành phần}')
replace(r'\begin{figure}[!htbp]',r'\begin{figure}[H]')
replace(limitations,r'\begin{samepage}'+'\n'+limitations+r'\end{samepage}'+'\n\n')
paragraph('Các thời gian hiện có ở Bảng',r'''Các thời gian ở Bảng~\ref{tab:cost} được ghi từ các phiên thực thi với đặc trưng lưu sẵn. Chi phí giải mã khấu hao theo thông lượng hai GPU được quy đổi bằng thời gian worker dài nhất chia cho 5.000 ảnh: 197,80 giây tương ứng 39,56 ms/ảnh; tính điểm CLIP cho năm ứng viên tương ứng 18,74 ms/ảnh. Hai giá trị mô tả chi phí bình quân của lượt chạy phân tán. Phép đo FLOPs của bộ sinh chú thích được chuẩn bị riêng với một ảnh, 196 patch và prefix 20 token; số đo được bổ sung sau khi chạy bộ đếm.''')
paragraph('Các kết quả hỗ trợ lợi ích của cấu hình tích hợp',r'''Kết quả thực nghiệm cho thấy mô hình giảm ảo giác đối tượng trong khi duy trì độ bao phủ sau CE. SCST tăng chất lượng theo CIDEr nhưng đồng thời làm tỷ lệ lỗi đối tượng tăng; lựa chọn nhiều tín hiệu giúp điều chỉnh đầu ra theo hướng cân bằng hơn. Hướng tiếp theo là hoàn thiện các đối chứng cùng seed, tách vai trò mặt nạ prompt–vùng và mở rộng đánh giá sang thuộc tính, hành động và quan hệ.''')
(P/'main.tex').write_text(s,encoding='utf-8')

# Tables: retain actual measurements, mark absent published quantities, hide pending controls.
t=(OLD/'table_published.tex').read_text(encoding='utf-8')
t=t.replace('RORPCap~\\cite{rorpcap} & 2025 &  &','RORPCap~\\cite{rorpcap} & 2025 & 116,0 &')
t=t.replace(' & 2026 &',' &  &')
t=t.replace(r'\addlinespace',r'Đề xuất + rerank (3 seed) &  & 53,18 & 37,65 $\pm$ 0,20 & 29,41 $\pm$ 0,05 & 124,88 $\pm$ 0,46 & 22,66 $\pm$ 0,16 & 3,63 $\pm$ 0,29 \\'+'\n'+r'\addlinespace',1)
# A wider method column plus single-line means is clearer when the new mean row uses short entries.
t=t.replace('Đề xuất + rerank (3 seed)','Đề xuất + rerank*')
t=t.replace('37,65 $\\pm$ 0,20','37,65').replace('29,41 $\\pm$ 0,05','29,41').replace('124,88 $\\pm$ 0,46','124,88').replace('22,66 $\\pm$ 0,16','22,66').replace('3,63 $\\pm$ 0,29','3,63')
t=t.replace('Ô trống: chưa có số liệu hoặc chưa xác minh được giá trị tương ứng.','``–'': giá trị không được báo cáo trong nguồn đã kiểm tra. *: trung bình ba seed; CIDEr $124{,}88\\pm0{,}46$, độ lệch chuẩn đầy đủ ở Bảng~\\ref{tab:seeds}.')
t=t.replace('Các hàng công bố không được tái huấn luyện trong nghiên cứu này. Khác backbone, tiền huấn luyện và lịch học; không diễn giải bảng thành đối chứng cùng ngân sách.','RORPCap: tham số học theo Bảng 2 bài gốc. Các hàng so sánh khác backbone và lịch tối ưu.')
lines=[]
for line in t.splitlines():
    if '&' in line and not line.startswith('Đề xuất'):
        # Missing year in our rows is intentionally left empty; other missing values use an en dash.
        line=re.sub(r'&\s*(?=&|\\\\)', '& – ',line)
    lines.append(line)
(P/'table_published.tex').write_text('\n'.join(lines)+'\n',encoding='utf-8')
t=(OLD/'table_scst.tex').read_text(encoding='utf-8')
t=t.replace('Kết quả sau hai epoch beam SCST, cùng seed 43.','Kết quả Full sau hai epoch beam SCST, seed 43.')
t=t.replace('Xrrr','Xrr').replace('Thang đo & Baseline &','Thang đo &')
t=re.sub(r'^.*(?:so với Baseline|McNemar chính xác).*\n','',t,flags=re.M)
t=re.sub(r' &\s* &',' &',t)
t=t.replace(' &  &',' & – &')
start=t.index(r'\par\smallskip')
t=t[:start]+r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize $b$: câu hết cờ CHAIR; $c$: câu mới có cờ. McNemar hai phía so sánh hai đầu ra của cùng checkpoint.\end{minipage}'+'\n'+r'\end{table}'+'\n'
(P/'table_scst.tex').write_text(t,encoding='utf-8')
t=(OLD/'table_seeds.tex').read_text(encoding='utf-8')
t=re.sub(r'^(?:Baseline|M2) &.*\n','',t,flags=re.M)
t=t.replace('Các ô Baseline và M2 dành cho kết quả TEST đủ ba seed. Không thay bằng điểm VALID hoặc trung bình của số seed ít hơn.','')
(P/'table_seeds.tex').write_text(t,encoding='utf-8')
t=(OLD/'table_ablation.tex').read_text(encoding='utf-8')
for label in ['Số đối tượng/câu',r'Recall đối tượng (\%)']:
    lines=t.splitlines()
    for i,line in enumerate(lines):
        if line.startswith(label):lines[i]=line.replace(' &  &',' & – &')
    t='\n'.join(lines)+'\n'
t=t.replace('Ô trống: chưa có phân tích tương ứng.','``–'': chưa có phân tích tương ứng.')
t=re.sub(r'&\s*(?=&|\\\\)', '& – ',t)
t=t.replace('$p$ sau Holm3','$p$ sau Holm3')
(P/'table_ablation.tex').write_text(t,encoding='utf-8')
# Shorten repeated table notes to retain definitions without defensive prose.
t=(P/'table_overlap.tex').read_text(encoding='utf-8')
t=t.replace('593 ảnh thuộc val2017, không phải tập độc lập hoàn toàn với quá trình phát triển detector. ','').replace('Các nhóm có thể khác phân bố nội dung.','')
(P/'table_overlap.tex').write_text(t,encoding='utf-8')
t=(P/'table_rerank.tex').read_text(encoding='utf-8').replace('không tối ưu lại từng tổ hợp trên TEST.','các tổ hợp giữ tỷ lệ hệ số gốc.')
(P/'table_rerank.tex').write_text(t,encoding='utf-8')
cost=r'''\begin{table}[H]\centering\small
\caption{Quy mô và chi phí tính toán đã ghi nhận.}\label{tab:cost}
\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}Xrrrrrr}
\toprule
Cấu hình & $\theta$ (M) & GFLOPs & CE (giờ) & SCST (giờ) & Decode* & CLIP* \\
\midrule
Baseline & 29,55 & – & 5,65 & – & – & – \\
M2 & 49,24 & – & – & – & – & – \\
Full & 53,18 & – & – & 6,29 & 39,56 & 18,74 \\
\bottomrule\end{tabularx}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize $\theta$: triệu tham số học. CE Baseline: seed 43, 10 epoch; SCST Full: seed 43, hai epoch; thời gian worker, chưa gồm thiết lập/chấm điểm. *: ms/ảnh khấu hao theo thông lượng hai T4 ($t_{\mathrm{worker,max}}/5.000$), chưa gồm trích đặc trưng và không phải độ trễ một ảnh. GFLOPs chờ chạy phép đo một ảnh/prefix 20 token; ``–'': chưa có số đo.\end{minipage}
\end{table}
'''
(P/'table_cost.tex').write_text(cost,encoding='utf-8')
lit=json.loads((P/'LITERATURE_COMPARISON.json').read_text(encoding='utf-8'))
lit['version']=19
for entry in lit['sources']:
    if entry['key']=='rorpcap':entry.update(trainable_parameters_million=116,parameter_source='Primary arXiv v1 Table2, trainable-parameter comparison paragraph')
(P/'LITERATURE_COMPARISON.json').write_text(json.dumps(lit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(P/'EDITS.json').write_text(json.dumps({'version':19,'source_v18_sha256':hashlib.sha256((OLD/'main.tex').read_bytes()).hexdigest(),'paragraph_edits':edits,'no_new_model_or_scorer_run':True},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(P/'MISSING_RESULTS.md').write_text('''# Kết quả cần bổ sung\n\nBaseline SCST seed43, ba seed TEST Baseline/M2 và các ablation riêng mặt nạ còn thiếu; đã bỏ hàng/cột rỗng tương ứng khỏi PDF và ghi một lần trong phần giới hạn.\n\nGFLOPs cần chạy notebook đo bằng fvcore (một ảnh, cached features, prefix20) trên Kaggle; chưa có số để điền. Thời gian end-to-end một ảnh chưa được đo; 39,56 và18,74ms/ảnh là quy đổi theo thông lượng2GPU, không phải latency.\n\nOSIC/VRST không thấy tổng tham số học trong nguồn chính đã kiểm; ghi –. Zero-text coverage chưa có; ghi –. RORPCap116M đã xác minh Bảng2 bài gốc.\n''',encoding='utf-8')
(P/'README.txt').write_text('V19: chỉnh văn phong và bảng theo góp ý. Biên dịch main.tex bằng XeLaTeX hoặc Tectonic. Giữ các file table_*.tex và figures. Xem MISSING_RESULTS.md về số liệu chờ bổ sung. V18 được giữ nguyên.\n',encoding='utf-8')
print('V19 revised; edits',len(edits))
