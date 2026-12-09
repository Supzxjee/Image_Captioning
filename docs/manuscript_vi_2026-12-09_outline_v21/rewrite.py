"""Rebuild v21 from preserved v20 and verified saved evidence; no model/scorer."""
from pathlib import Path
import csv,hashlib,json,math,re,statistics
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_outline_v20'
def read(path):return json.loads((R/path).read_bytes())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def save(name,text):(P/name).write_text(text,encoding='utf8')
def jsave(name,data):save(name,json.dumps(data,ensure_ascii=False,indent=2)+'\n')
arch=read('experiments/detector_overlap_subsets/MCNEMAR_ARCHITECTURE.json')['rows']
obj=read('experiments/detector_overlap_subsets/MCNEMAR_FULL5000.json')['rows']
full=read('experiments/beam_scst_epoch2/RUN1_RESULT.json')
sources=[('Baseline–Full CE',arch[0]['b'],arch[0]['c']),('M2–Full CE',arch[1]['b'],arch[1]['c']),('DC–DCO CE',obj[1]['b'],obj[1]['c']),('DC–DCO SCST',obj[2]['b'],obj[2]['c']),('Full–rerank SCST',full['TEST']['changes']['CHAIR_repairs'],full['TEST']['changes']['CHAIR_new_flags'])]
holm=[]
for label,b,c in sources:holm.append(dict(comparison=label,b=b,c=c,p_exact=min(1,2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c))))
running=0
for rank,row in enumerate(sorted(holm,key=lambda x:x['p_exact'])):
    running=max(running,(5-rank)*row['p_exact']);row['p_Holm']=min(1,running)
assert abs(holm[0]['p_Holm']-.00023157565450017016)<1e-15
# The family scope is newly specified in the user's revised outline, not backdated.
jsave('HOLM_FAMILY_FIVE.json',dict(date='2026-12-09',scope='Five reported manuscript comparisons; revised editorial family, not pre-registration',rows=holm,models_or_scorers_run=False))
zero_root=R/'experiments/prompt_text_ablation/test_v193_review_cache'
zero=read('experiments/prompt_text_ablation/TEST_RESULT.json');sent=json.loads((zero_root/'chair_output.json').read_bytes())['sentences']
caps={r['coco_id']:r['caption'] for r in json.loads((zero_root/'captions.json').read_bytes())}
reference=json.loads((R/'experiments/beam_scst_epoch2/run1_review_cache/test/rerank/decoder_rank0_chair_output.json').read_bytes())['sentences']
gt={r['image_id']:set(r['mscoco_gt_words']) for r in reference}
assert len(sent)==len(caps)==5000 and set(caps)==set(gt)
assert all(r['caption']==caps[r['image_id']] and set(r['mscoco_gt_words'])==gt[r['image_id']] for r in sent)
counts=dict(images=5000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in sent),hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in sent),object_mentions=sum(len(r['mscoco_generated_words']) for r in sent),recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in sent),reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in sent))
assert counts==zero['chair_counts'] and abs(counts['recalled_unique']/counts['reference_unique']-zero['metrics']['Recall'])<1e-12
coverage=dict(counts=counts,mentions_per_caption=counts['object_mentions']/5000,Recall_percent=100*counts['recalled_unique']/counts['reference_unique'],saved_CHAIR_sha256=sha(zero_root/'chair_output.json'),saved_captions_sha256=sha(zero_root/'captions.json'),consistent_GT_verified=True,scorer_executed=False)
jsave('ZERO_TEXT_COVERAGE.json',coverage)

s=(OLD/'main.tex').read_text(encoding='utf8')
def replace(old,new):
    global s
    assert old in s,old[:90]
    s=s.replace(old,new)
def paragraph_start(prefix,new):
    global s
    found=re.search(r'^'+re.escape(prefix)+r'.*?(?=\n\n|\Z)',s,re.M|re.S)
    assert found,prefix
    replace(found.group(),new)
replace('($p=0{,}0003$ sau hiệu chỉnh Holm)','($p=0{,}0002$ sau hiệu chỉnh Holm)')
replace('Trên MS COCO Karpathy, mô hình sau CE tăng CIDEr','Trong đối chứng cùng seed trên MS COCO Karpathy, mô hình sau CE tăng CIDEr')
replace('Ở hướng cải thiện biểu diễn ảnh, OSIC~\\cite{osic} nghiên cứu kiến trúc chú thích một giai đoạn và VRST~\\cite{vrst} chú trọng quan hệ không gian.','Ở hướng cải thiện biểu diễn ảnh, VRST~\\cite{vrst} khai thác quan hệ không gian giữa các đối tượng.')
replace('Cấu hình ViT-B/16 đạt 119,9 CIDEr sau CE và 132,7 sau SCST, tạo mốc đối chiếu cho nghiên cứu này.','Cấu hình ViT-B/16 đạt 119,9 CIDEr sau CE, tạo mốc đối chiếu cùng backbone cho nghiên cứu này.')
replace('OSIC~\\cite{osic} xây dựng mô hình một giai đoạn với bộ mã hóa Swin Transformer. ','')
paragraph_start('SmallCap~',r'''SmallCap~\cite{smallcap} đưa chú thích truy hồi vào decoder ngôn ngữ tiền huấn luyện; ViPCap~\cite{vipcap} khai thác văn bản truy hồi ở phía biểu diễn thị giác. Hai hướng này bổ sung ngữ nghĩa từ các ảnh liên quan, nhưng thông tin truy hồi có thể chứa chi tiết chỉ đúng với ảnh nguồn.''')
paragraph_start('RORPCap~',r'''RORPCap~\cite{rorpcap} rút các từ chỉ đối tượng và quan hệ để xây dựng prompt, kết hợp với đặc trưng thị giác được ánh xạ qua mạng Mamba rồi đưa vào GPT-2. Cách biểu diễn này tổ chức nội dung theo thành phần ngữ nghĩa thay vì chỉ dựa vào một véc-tơ ảnh toàn cục. Tuy nhiên, các từ chỉ đối tượng và quan hệ trong prompt cần được xem xét cùng bằng chứng không gian của ảnh; điểm tương đồng ngữ nghĩa riêng lẻ chưa xác định vị trí mà thông tin đó mô tả.

RACap~\cite{racap} trích các thành phần chủ thể, vị ngữ, đối tượng và môi trường từ văn bản truy hồi, sau đó kết hợp với các slot thị giác để bổ sung biểu diễn quan hệ. So với truy hồi nguyên câu, cấu trúc này làm rõ thành phần tham gia và mối liên hệ trong mô tả. Nguồn ngữ nghĩa vẫn xuất phát từ nội dung truy hồi, nên việc đưa thông tin ấy vào bộ sinh cần cân nhắc mức phù hợp với ảnh đích.

Trong phương pháp đề xuất, nguồn ngữ nghĩa toàn cục được xây dựng từ chú thích TRAIN, còn prompt riêng ảnh được tạo từ dự đoán đối tượng và tương tác. Mỗi slot kết hợp ngôn ngữ với đặc trưng ROI và hình học. Liên kết ROI đồng thời xác định các patch được phép cập nhật trong M3, qua đó gắn nội dung prompt với vị trí ảnh trước khi giải mã. Phạm vi nghiên cứu tập trung vào cách kết hợp và điều hướng thông tin này; độ đo chất lượng câu, ảo giác và độ bao phủ được báo cáo đồng thời.''')
replace('SCST giữ nguyên kiến trúc đã học CE, dùng Adam','SCST được thực hiện trong hai epoch để khảo sát thay đổi chất lượng và ảo giác khi tối ưu CIDEr, giữ nguyên kiến trúc đã học CE. Lượt này dùng Adam')
replace('Holm được áp dụng trong từng họ kiểm định; ký hiệu Holm3 chỉ hiệu chỉnh Holm trong họ ba kiểm định.','Hiệu chỉnh Holm được áp dụng chung cho năm phép so sánh được báo cáo: Baseline–Full và M2–Full sau CE, $DC$–$DCO$ sau CE và SCST, cùng Full–rerank sau SCST. Các giá trị $p$ sau hiệu chỉnh thuộc cùng họ này.')
replace('Các công trình công bố được đối chiếu cùng bộ chia dữ liệu và giai đoạn tối ưu; các đặc điểm backbone, tiền huấn luyện và lịch học được ghi kèm khi phân tích.','Các công trình công bố được đối chiếu ở giai đoạn CE; phần SCST tập trung vào diễn biến của các cấu hình trong cùng hệ thống.')
start=s.index(r'\begin{algorithm}[H]');end=s.index(r'\FloatBarrier',start)
alg=r'''\noindent\begin{minipage}[t]{0.485\linewidth}
\hrule\smallskip\captionsetup{font=small}\captionof{algorithm}{Huấn luyện}\label{alg:train}
\fontsize{8.6}{10.4}\selectfont
\begin{algorithmic}[1]
\Require TRAIN, VALID; đặc trưng và prompt đã lưu
\State Giữ cố định CLIP và detector
\For{$e=1,\ldots,10$}
\State Với từng lô TRAIN, tạo bộ nhớ M2–M3; cập nhật mô hình bằng CE
\State Chấm VALID; lưu checkpoint có CIDEr cao nhất
\EndFor
\State Nạp checkpoint CE đã chọn
\For{$e=1,2$}
\State Với từng lô TRAIN, sinh 5 beam; tính thưởng CIDEr-D và trung bình thưởng
\State Cập nhật bằng (\ref{eq:scst}); lưu checkpoint cuối epoch
\EndFor
\end{algorithmic}\smallskip\hrule
\end{minipage}\hfill
\begin{minipage}[t]{0.485\linewidth}
\hrule\smallskip\captionsetup{font=small}\captionof{algorithm}{Sinh và lựa chọn chú thích}\label{alg:infer}
\fontsize{8.6}{10.4}\selectfont
\begin{algorithmic}[1]
\Require Ảnh $I$; ngân hàng M1; trọng số mô hình
\State Mã hóa patch CLIP và chiếu về 512 chiều
\State Tạo hai bộ nhớ qua M2
\State Tạo prompt và liên kết ROI từ UPT–YOLO
\State Kết hợp chữ, ROI và hình học thành slot
\State Cập nhật bộ nhớ bằng mặt nạ M3
\State Decoder sinh 5 beam, tối đa 20 token mỗi câu
\State Tính $D,C,O$; chọn theo (\ref{eq:rerank}), ưu tiên beam trước nếu hòa
\Ensure Chú thích $\hat y$; không dùng tham chiếu ảnh $I$
\end{algorithmic}\smallskip\hrule
\end{minipage}

'''
s=s[:start]+alg+s[end:]
paragraph_start('Bảng~\\ref{tab:published} đối chiếu',r'''Bảng~\ref{tab:published} lựa chọn mốc Transformer dùng cùng backbone CLIP ViT-B/16 và các phương pháp gần đây khai thác thông tin đối tượng–quan hệ, chỉ đối chiếu ở giai đoạn CE. Trên ba seed, phương pháp đề xuất đạt $121{,}76\pm0{,}19$ CIDEr; sau rerank đạt $124{,}88\pm0{,}46$. Giá trị sau rerank cao hơn các mức công bố của RORPCap (120,5) và RACap (123,0), gần mức 125,0 của VRST. Rerank sử dụng thêm CLIP và YOLO khi lựa chọn đầu ra. Các phương pháp khác kiến trúc và lịch học; phép đối chiếu cung cấp bối cảnh cho kết quả, còn tác động của từng thành phần được khảo sát bằng các đối chứng nội bộ.''')
paragraph_start('Sau SCST, mốc Transformer', '')
paragraph_start('Trên Full seed 43, CE đạt',r'''Bảng~\ref{tab:scst} trình bày chuỗi checkpoint Full cùng seed 43. Sau CE, mô hình đạt 121,98 CIDEr và CHAIRs 4,06\%. Sau một và hai epoch SCST, CIDEr tăng lên 129,61 và 132,55, trong khi CHAIRs tăng lên 5,06\% và 5,42\%. Kết quả cho thấy tối ưu theo phần thưởng CIDEr cải thiện độ phù hợp với tham chiếu nhưng không đồng thời kiểm soát lỗi đối tượng trong chuỗi checkpoint này.''')
paragraph_start('Rerank trên checkpoint SCST',r'''Rerank checkpoint SCST epoch 2 giảm CHAIRs từ 5,42\% xuống 4,04\% và CHAIRi từ 3,56\% xuống 2,69\%, đồng thời tăng CIDEr từ 132,55 lên 132,85. Có 94 câu hết cờ và 25 câu mới có cờ, giảm ròng 69 câu; $p$ sau Holm bằng $4{,}03\times10^{-10}$. BLEU-4 giảm từ 40,36 xuống 40,04, thể hiện sự đánh đổi khi lựa chọn giữa các ứng viên.

Baseline cùng seed sau hai epoch SCST đạt 128,07 CIDEr và CHAIRs 7,20\%. Full trước rerank cao hơn 4,48 CIDEr, giảm 1,78 điểm phần trăm CHAIRs; recall đối tượng nhích từ 46,89\% lên 47,26\%. Phép đối chiếu này sử dụng cùng lịch SCST và cùng cách lấy câu đầu beam, cho thấy lợi ích quan sát được của cấu hình đầy đủ vẫn hiện diện sau tối ưu CIDEr.''')
replace('sau Holm3 lần lượt bằng 0,000347 và 0,016685','sau Holm lần lượt bằng 0,000232 và 0,016685')
paragraph_start('Số đối tượng trung bình mỗi câu',r'''Số lần nhắc đối tượng trung bình mỗi câu của Baseline, M2, zero-text và Full lần lượt là 1,460, 1,469, 1,459 và 1,463; recall tương ứng là 42,97\%, 43,45\%, 43,34\% và 43,49\%. So với M2, Full giảm CHAIRs trong khi giữ gần tương đương số lần nhắc và recall. Các kết quả này hỗ trợ việc xem xét mức giảm cờ cùng độ đầy đủ của câu, thay vì chỉ lựa chọn mô tả ít đối tượng hơn.''')
paragraph_start('Trên cùng 25.000 ứng viên',r'''Trên cùng 25.000 ứng viên SCST, chuyển từ $D+C$ sang $D+C+O$ đổi chú thích ở 172 ảnh; 47 câu hết cờ và hai câu mới có cờ. CHAIRs giảm từ 4,94\% xuống 4,04\%, đồng thời CIDEr tăng 0,35. Với CE, số chuyển trạng thái tương ứng là $49/3$. Giá trị $p$ sau Holm của hai phép so sánh CE và SCST lần lượt bằng $4{,}17\times10^{-11}$ và $2{,}18\times10^{-11}$. Các kiểm định này đánh giá thay đổi cờ CHAIR trên từng ảnh.''')
paragraph_start('Các thời gian ở Bảng',r'''Các thời gian ở Bảng~\ref{tab:cost} được ghi từ các phiên thực thi với đặc trưng lưu sẵn. Baseline mất 5,65 giờ worker cho CE và 5,44 giờ cho hai epoch SCST; Full mất 6,29 giờ cho hai epoch SCST. Đây là các lượt chạy khác nhau, chưa phải phép đo tăng tốc trên cùng phiên phần cứng. Chi phí giải mã Full được quy đổi từ 197,80 giây cho 5.000 ảnh thành 39,56 ms/ảnh; chấm CLIP cho năm ứng viên tương ứng 18,74 ms/ảnh. Các giá trị mô tả thông lượng bình quân hai GPU, chưa bao gồm trích đặc trưng từ ảnh mới.''')
replace('đối chứng Baseline sau SCST cùng seed và nhiều seed cho các nhánh còn được hoàn thiện.','các so sánh sau SCST hiện có một seed và các nhánh khác nhau về số tham số. TEST đã được quan sát qua các báo cáo tuần; khảo sát trọng số trên VALID là xác minh hồi cứu của cấu hình đang dùng.')
replace('TEST đã được quan sát qua các lần báo cáo tuần trong quá trình phát triển, trong khi checkpoint CE được chọn bằng CIDEr VALID. Khảo sát trọng số trên VALID được trình bày như xác minh hồi cứu của cấu hình đang dùng. ','Checkpoint CE được chọn bằng CIDEr VALID. ')
replace('hoàn thiện các đối chứng cùng seed, kiểm tra riêng liên kết prompt–vùng','hoàn thiện thực nghiệm nhiều seed cho các nhánh, kiểm tra riêng liên kết prompt–vùng')
assert 'Holm3' not in s and '\\cite{osic}' not in s and '132,7' not in s
save('main.tex',s)

t=r'''\begin{table}[H]\centering\small
\caption{Đối chiếu kết quả sau CE trên MS COCO Karpathy TEST.}\label{tab:published}
\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}Xrrrrrrr}
\toprule
Phương pháp & Năm & $\theta$ (M) & BLEU-4 & METEOR & CIDEr & SPICE & CHAIRs \\
\midrule
\shortstack[l]{Transformer + CLIP\\ViT-B/16~\cite{barraco}} & 2022 & – & 37,2 & 28,4 & 119,9 & 21,3 & – \\
RORPCap~\cite{rorpcap} & 2025 & 116,0 & 36,7 & 28,8 & 120,5 & 22,0 & – \\
RACap~\cite{racap} & 2025 & 10,8 & 37,9 & 28,8 & 123,0 & 22,1 & – \\
VRST~\cite{vrst} & 2025 & – & 38,6 & 29,2 & 125,0 & 22,0 & – \\
Đề xuất* &  & 53,18 & 37,80 & 28,78 & 121,76 & 21,78 & 4,17 \\
Đề xuất + rerank* &  & 53,18 & 37,65 & 29,41 & 124,88 & 22,66 & 3,63 \\
\bottomrule\end{tabularx}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize $\theta$: triệu tham số học; CHAIRs theo \%; dấu –: không được báo cáo. *: trung bình ba seed; độ lệch chuẩn ở Bảng~\ref{tab:seeds}. RORPCap/RACap là bản arXiv năm 2025. Các công trình khác kiến trúc và lịch học; rerank dùng thêm CLIP và YOLO khi suy luận.\end{minipage}
\end{table}
'''
save('table_published.tex',t)
scst1=read('experiments/beam_scst_epoch1/TEST_RESULT.json')
baseline=read('experiments/multiseed_completion/BASELINE_SCST43_V18_RESULT.json')['TEST']['metrics']
columns=[baseline,scst1['CE_metrics']['decoder_rank0'],scst1['SCST_metrics']['decoder_rank0'],full['TEST']['metrics']['decoder_rank0'],full['TEST']['metrics']['clip_object_fixed']]
def number(v):return f'{v:.2f}'.replace('.',',')
t=r'''\begin{table}[H]\centering\small
\caption{Diễn biến sau CE, SCST và lựa chọn đầu ra, seed 43.}\label{tab:scst}
\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}Xrrrrr}
\toprule
Thang đo & \shortstack{Baseline\\SCST 2} & Full CE & \shortstack{Full\\SCST 1} & \shortstack{Full\\SCST 2} & \shortstack{Full SCST 2\\+ rerank} \\
\midrule
'''
for metric,label in [('BLEU_1','BLEU-1'),('BLEU_4','BLEU-4'),('METEOR','METEOR'),('ROUGE_L','ROUGE-L'),('CIDEr','CIDEr'),('SPICE','SPICE'),('CHAIRs',r'CHAIRs (\%)'),('CHAIRi',r'CHAIRi (\%)'),('Recall',r'Recall (\%)')]:
    values=[100*x[metric] for x in columns];best=min(values) if metric.startswith('CHAIR') else max(values)
    t+=label+' & '+' & '.join((r'\textbf{'+number(v)+'}') if v==best else number(v) for v in values)+r' \\'+'\n'
t+=r'''\midrule
$b/c$ so với Full SCST 2 & – & – & – & – & $94/25$ \\
$p$ sau Holm & – & – & – & – & $4{,}03\times10^{-10}$ \\
\bottomrule\end{tabularx}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize SCST 1/2: số epoch học tiếp; các cột trước rerank lấy câu đầu beam. $b$: câu hết cờ, $c$: câu mới có cờ. $p$ thuộc họ năm phép so sánh ở Mục 4.3.\end{minipage}
\end{table}
'''
save('table_scst.tex',t)
t=(OLD/'table_ablation.tex').read_text(encoding='utf8').replace('1,469 & – & 1,463','1,469 & 1,459 & 1,463').replace('43,45 & – & 43,49','43,45 & 43,34 & 43,49').replace('Holm3','Holm').replace('0,00035','0,00023').replace('``–: chưa có phân tích tương ứng.','Dấu –: chưa có kiểm định tương ứng.')
save('table_ablation.tex',t)
t=r'''\begin{table}[H]\centering\small
\caption{Quy mô và chi phí tính toán đã ghi nhận.}\label{tab:cost}
\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{>{\raggedright\arraybackslash}Xrrrrr}
\toprule
Cấu hình & $\theta$ (M) & CE (giờ) & SCST (giờ) & Decode* & CLIP* \\
\midrule
Baseline & 29,55 & 5,65 & 5,44 & – & – \\
M2 & 49,24 & – & – & – & – \\
Full & 53,18 & – & 6,29 & 39,56 & 18,74 \\
\bottomrule\end{tabularx}
\par\smallskip\begin{minipage}{\linewidth}\footnotesize $\theta$: triệu tham số học. CE: 10 epoch; SCST: hai epoch; seed 43, thời gian worker chưa gồm thiết lập/chấm điểm. *: ms/ảnh theo thông lượng hai T4 ($t_{\mathrm{worker,max}}/5.000$), chưa gồm trích đặc trưng và không phải độ trễ một ảnh. Dấu –: chưa có phép đo đầy đủ.\end{minipage}
\end{table}
'''
save('table_cost.tex',t)
# Remove the now-uncited OSIC entry; keep all other verified references in first-cite order.
oldrefs=(OLD/'references.tex').read_text(encoding='utf8')
entries=dict(re.findall(r'\\bibitem\{([^}]+)\}\s*(.*?)(?=\\bibitem\{|\\end\{thebibliography\})',oldrefs,re.S))
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:'' if m.group(1)=='references.tex' else (P/m.group(1)).read_text(encoding='utf8'),s)
keys=[]
for group in re.findall(r'\\cite\{([^}]+)\}',expanded):
    for key in group.split(','):
        if key not in keys:keys.append(key)
assert len(keys)==30 and 'osic' not in keys
save('references.tex',r'\renewcommand{\refname}{VI. TÀI LIỆU THAM KHẢO}'+'\n'+r'\begin{thebibliography}{99}\fontsize{8.7}{9.7}\selectfont\raggedright\setlength{\itemsep}{0pt}'+'\n'+'\n'.join(r'\bibitem{'+k+'} '+entries[k].strip() for k in keys)+'\n'+r'\end{thebibliography}'+'\n')
jsave('V21_CHANGES.json',dict(version=21,source_v20_sha256=sha(OLD/'main.tex'),outline_sha256=sha(P/'OUTLINE_SOURCE.md'),tables=7,figures=4,algorithms=2,references=30,Holm_family_size=5,zero_text_coverage=coverage,Baseline_SCST_source='ducanh2403/baseline-ce-seed43-fresh-ce10/18',models_or_scorers_run=False))
save('README.txt','V21 theo dàn ý 09/12/2026: so sánh công bố chỉ sau CE; phân tích SCST nội bộ và thêm Baseline SCST cùng seed. Bảy bảng, bốn hình, hai thuật toán gọn. Biên dịch main.tex bằng XeLaTeX/Tectonic, giữ các file .sty/.tex và figures. Cambria nếu máy có sẵn, TeX Gyre Termes là font thay thế; không kèm font thương mại. Tên tác giả để trống.\n')
save('MISSING_RESULTS.md','# Kết quả còn thiếu\n\nChưa có TEST M2 seed43/v232, TEST CE Baseline seed43 và ba seed TEST cho Baseline/M2. Không điền từ VALID. Chưa có FLOPs: bỏ cột theo dàn ý, không suy đoán. Các chi phí chưa đo đầy đủ giữ dấu –. Độ bao phủ zero-text đã bổ sung từ đầu ra CHAIR lưu sẵn; Baseline SCST43 đã có kết quả v18.\n')
print('V21 rewritten; Holm',holm,'zero coverage',coverage['mentions_per_caption'],coverage['Recall_percent'])
