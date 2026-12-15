from pathlib import Path
import json,shutil
R=Path.cwd();P=R/'experiments/m2_only_beam_scst';Q=R/'.git/m2review1512/TEST_epoch2/rerank';O=R/'docs/m2_update_2026-12-15';O.mkdir(exist_ok=True);(O/'figures').mkdir(exist_ok=True)
meta=json.loads((P/'RUN1_RESULT.json').read_bytes())
base=json.loads((P.parent/'multiseed_completion/baseline43_scst_v18_cache/TEST_epoch2/chair_output.json').read_bytes())['sentences']
a,b=[json.loads((Q/(n+'_chair_output.json')).read_bytes())['sentences'] for n in ['decoder_rank0','clip_object_fixed']]
data=[{r['image_id']:r for r in x} for x in [base,a,b]]
notes={1353:'Mô hình cơ sở nhắc đến hành lý, trong khi M2 mô tả nhóm trẻ em trên đoàn tàu đồ chơi. Cả hai mô hình vẫn dùng từ riding.',523816:'Xếp hạng lại chọn snowboard thay cho skis. Tấm ván đơn hiện rõ trong ảnh, phù hợp với câu được chọn.',7288:'Cả năm ứng viên của M2 đều chứa phone. Vật thể bên trái là bảng điều khiển bồn cầu. Xếp hạng lại không khắc phục được lỗi khi tập ứng viên thiếu câu đúng.',224974:'Từ orange mô tả màu lông mèo nhưng bị CHAIR ánh xạ sang lớp quả cam. Đây là cờ sai do đa nghĩa, cần phân biệt với lỗi quan sát trên ảnh.'}
tex=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=19mm]{geometry}
\usepackage{fontspec,graphicx,booktabs,tabularx,float}
\setmainfont{Times New Roman}\renewcommand{\tablename}{Bảng}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\begin{document}
\begin{center}\Large\bfseries Cập nhật kết quả M1 + M2 và xếp hạng lại\end{center}
Tập TEST gồm 5.000 ảnh. Các cấu hình dưới đây dùng cùng seed 43 và hai epoch beam SCST. Nguồn CE của M2 là notebook ducanh3/notebook7bc83c4c76, phiên bản 232. M2 giữ ngân hàng ngữ nghĩa M1, ba khối căn chỉnh M2 và decoder. M3 đã được loại bỏ. Nguồn Save Version của lượt SCST mới đang chờ xác nhận.
\begin{table}[H]\centering
\caption{Kết quả sau hai epoch SCST, seed 43.}
\begin{tabular}{lrrrr}\toprule
Cấu hình & CIDEr & BLEU-4 & CHAIRs (\%) & CHAIRi (\%)\\\midrule
'''
for label,key in [('Cơ sở','baseline'),('M2','M2'),('M2 + xếp hạng lại','M2_XHL')]:
 m=meta['TEST'][key];tex+=label+' & '+' & '.join(f'{100*m[k]:.2f}'.replace('.',',') for k in ['CIDEr','BLEU_4','CHAIRs','CHAIRi'])+r'\\'+'\n'
tex+=r'''\bottomrule\end{tabular}\end{table}
M2 tăng 4,97 CIDEr và giảm 0,92 điểm phần trăm CHAIRs so với mô hình cơ sở. Xếp hạng lại tiếp tục tăng 0,56 CIDEr và giảm 1,36 điểm phần trăm CHAIRs. Recall đối tượng của M2 trước và sau xếp hạng lại lần lượt là 47,20\% và 47,21\%. Có 96 câu hết cờ CHAIR và 28 câu mới bị gắn cờ.

McNemar chính xác hai phía cho so sánh cơ sở với M2 và M2 với M2 sau xếp hạng lại có giá trị p sau Holm lần lượt là 0,0121 và $2,62\times10^{-9}$. Hiệu chỉnh này thuộc họ bốn so sánh bổ sung trong báo cáo RUN1\_RESULT.json, không gộp với các họ kiểm định lịch sử. Chênh lệch CIDEr chưa có khoảng tin cậy trong phân tích này.

So với cấu hình có M3 sau xếp hạng lại, M2 có CIDEr cao hơn 0,74 điểm nhưng CHAIRs tăng từ 4,04\% lên 4,92\%. Kết quả thể hiện đánh đổi giữa chất lượng chú thích tổng thể và lỗi đối tượng. Các kết luận sau SCST hiện dựa trên một seed.



Ảnh hưởng thành phần được đánh giá trên cùng 25.000 ứng viên. D biểu diễn điểm decoder, C là độ phù hợp ảnh--văn bản và O là tính nhất quán đối tượng. Bảng dưới dùng trọng số theo tỷ lệ 3/4/3 rồi chuẩn hóa trên các thành phần còn lại.
\newpage
\begin{center}\large\bfseries Phân tích định tính\end{center}
Các ảnh được chọn có chủ đích để minh họa cải thiện, lỗi còn lại và giới hạn của thước đo. Chúng không dùng để ước lượng tần suất lỗi. Ảnh và câu dưới đây đều thuộc lượt TEST đã báo cáo.
'''
for idx,i in enumerate(notes):
 src=R/f'.git/m2review1512/{i}.jpg' if i==523816 else R/f'tmp/method_docx_20261127/qualitative/coco_{i}.jpg'
 shutil.copyfile(src,O/f'figures/{i}.jpg')
 tex+='\n\n'+r'\begin{minipage}{0.28\linewidth}\centering\includegraphics[width=\linewidth,height=47mm,keepaspectratio]{figures/'+str(i)+r'.jpg}\end{minipage}\hfill\begin{minipage}{0.69\linewidth}'+'\n'
 tex+=r'\textbf{COCO '+str(i)+r'}\par'+'\n'
 for label,d in zip(['Cơ sở','M2','M2 + xếp hạng lại'],data):tex+=r'\textbf{'+label+r'} '+d[i]['caption']+r'\par'+'\n'
 tex+=r'\smallskip '+notes[i]+r'\end{minipage}\par\vspace{7mm}'+'\n'
ab=json.loads((P/'SEVEN_RESULT.json').read_bytes())
table=r'''\begin{table}[H]\centering
\caption{Ảnh hưởng các tín hiệu xếp hạng lại trên M2 sau SCST.}
\small\begin{tabular}{lrrrrrr}\toprule
Tín hiệu & CIDEr & BLEU-4 & CHAIRs & CHAIRi & Recall & Đối tượng/câu\\\midrule
'''
for key,m in ab['metrics'].items():
 label={'DC':'D+C','DO':'D+O','CO':'C+O','DCO':'D+C+O'}.get(key,key)
 table+=label+' & '+' & '.join(f'{100*m[k]:.2f}'.replace('.',',') for k in ['CIDEr','BLEU_4','CHAIRs','CHAIRi','Recall'])+' & '+f"{m['object_mentions']:.3f}".replace('.',',')+r'\\'+'\n'
table+=r'''\bottomrule\end{tabular}\par\smallskip
CHAIRs, CHAIRi và Recall được trình bày theo phần trăm.
\end{table}
D+C+O đạt CIDEr cao nhất trong bảy cấu hình đã khảo sát. So với D+C, thêm O giảm số câu bị gắn cờ từ 292 xuống 246, gồm 47 câu hết cờ và một câu mới bị gắn cờ. Kiểm định McNemar chính xác hai phía cho so sánh bổ sung này có $p=3,48\times10^{-13}$ chưa hiệu chỉnh đa kiểm định. CIDEr tăng 0,10 điểm, còn recall giảm từ 47,27\% xuống 47,21\%.

Chỉ dùng O cho CHAIRs thấp nhất, 3,32\%, đồng thời giảm recall xuống 45,54\% và số đối tượng trung bình xuống 1,523 mỗi câu. D+O đạt CHAIRs 4,84\%, thấp hơn 4,92\% của D+C+O, nhưng CIDEr thấp hơn 0,41 điểm. Do đó, các tín hiệu thể hiện đánh đổi giữa mức bao phủ, chất lượng chú thích và lỗi đối tượng. Không suy ra một tổ hợp tốt nhất theo mọi tiêu chí. Công thức D+C+O được giữ cố định sau đánh giá.
'''
tex=tex.replace(r'\newpage',table+r'\newpage',1)
tex+=r'\end{document}'
(O/'main.tex').write_text(tex,encoding='utf8')
(O/'QUALITATIVE.json').write_text(json.dumps([dict(image_id=i,captions=[d[i]['caption'] for d in data],CHAIR_flags=[d[i]['mscoco_hallucinated_words'] for d in data],visual_note=notes[i]) for i in notes],ensure_ascii=False,indent=2),encoding='utf8')
