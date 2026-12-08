"""Compose the Vietnamese manuscript from audited results; no model or scorer."""
from pathlib import Path
import csv, json, re

P=Path(__file__).resolve().parent
R=P.parents[1]
OLD=R/'docs/manuscript_vi_2026-12-01_journal_style'
def read(path):return json.loads((R/path).read_text(encoding='utf-8'))
def csvread(path):
    with (R/path).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write(name,text):(P/name).write_text(text,encoding='utf-8')
def num(value,d=2):return '' if value is None else f'{value:.{d}f}'.replace('.',',')
def row(values):return ' & '.join(map(str,values))+r' \\'+'\n'
def table(name,caption,label,columns,header,body,note=''):
    write(name,r'\begin{table}[H]\centering\small'+'\n'+r'\caption{'+caption+r'}\label{'+label+'}\n'+
          r'\setlength{\tabcolsep}{4pt}\begin{tabularx}{\linewidth}{'+columns+'}\n'+r'\toprule'+'\n'+header+r'\midrule'+'\n'+body+r'\bottomrule\end{tabularx}'+'\n'+
          (r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize '+note+r'\end{minipage}'+'\n' if note else '')+r'\end{table}'+'\n')

# 1. Published rows: own author rows only, CE and SCST separated.
literature=json.loads((OLD/'LITERATURE_COMPARISON.json').read_text(encoding='utf-8'))
items={s['key']:s for s in literature['sources']}
items['rorpcap']=dict(key='rorpcap',method='RORPCap',year=2025,rows=[dict(stage='CE',BLEU4=36.7,METEOR=28.8,CIDEr=120.5,SPICE=22.)])
items['racap']=dict(key='racap',method='RACap',year=2025,rows=[dict(stage='CE',BLEU4=37.9,METEOR=28.8,CIDEr=123.,SPICE=22.1)])
items['smallcap']['trainable_million']=7
items['vipcap']['trainable_million']=14
items['racap']['trainable_million']=10.8
body=''
for stage in ['CE','SCST']:
    body+=r'\multicolumn{8}{l}{\textit{'+('Sau CE' if stage=='CE' else 'Sau tối ưu CIDEr bằng SCST')+r'}} \\'+'\n'
    for key in ['smallcap','vipcap','rorpcap','racap','osic','vrst']:
        item=items[key]
        for v in item['rows']:
            if (v['stage']=='CE') != (stage=='CE'):continue
            body+=row([item['method']+r'~\cite{'+key+'}',str(item['year']),num(item.get('trainable_million'),1),num(v.get('BLEU4'),1),num(v.get('METEOR'),1),num(v.get('CIDEr'),1),num(v.get('SPICE'),1),''])
    own=[37.7414653335,28.8290076991,121.6375484865,21.8526725834,3.96] if stage=='CE' else [40.3556030845,29.116,132.547371,23.06,5.42]
    # Display values for SCST are the verified prior manuscript row, not recomputed scorer output.
    own=['37,74','28,83','121,64','21,85','3,96'] if stage=='CE' else ['40,36','29,12','132,55','23,06','5,42']
    body+=row(['Đề xuất'+(' (seed 42)' if stage=='CE' else ' (seed 43)'),'2026','53,18']+own)
    if stage=='SCST':body+=row(['Đề xuất + rerank','2026','53,18','40,04','29,34','132,85','23,55','4,04'])
    if stage=='CE':body+=r'\addlinespace'+'\n'
table('table_published.tex','Đối chiếu kết quả công bố trên MS COCO Karpathy TEST.','tab:published',r'>{\raggedright\arraybackslash}Xrrrrrrr',row(['Phương pháp','Năm',r'$\theta$ (M)','BLEU-4','METEOR','CIDEr','SPICE','CHAIRs']),body,
      r'$\theta$: triệu tham số có thể học; CHAIRs tính theo \%. Ô trống: chưa có số liệu hoặc chưa xác minh được giá trị tương ứng. RORPCap/RACap là bản arXiv năm 2025. Các hàng công bố không được tái huấn luyện trong nghiên cứu này. Khác backbone, tiền huấn luyện và lịch học; không diễn giải bảng thành đối chứng cùng ngân sách.')

# 2. Same-seed SCST comparison: leave baseline43 unfilled.
oldscst=(OLD/'table_scst.tex').read_text(encoding='utf-8')
body=''
for line in oldscst.splitlines():
    if ' & ' in line and not line.startswith('Thang đo'):
        cells=[x.strip().replace(r'\\','').strip() for x in line.split('&')]
        if len(cells)==4:body+=row([cells[0],'',cells[2],cells[3]])
body+=r'\midrule'+'\n'+row([r'$b/c$ so với Baseline','','',''])+row([r'$p$ McNemar chính xác','','',''])
body+=row([r'$b/c$ so với Full top 1','','',r'$94/25$'])
body+=row([r'$p$ chính xác so với Full top 1','','',r'$1{,}34\times10^{-10}$'])
table('table_scst.tex','Kết quả sau hai epoch beam SCST, cùng seed 43.','tab:scst',r'>{\raggedright\arraybackslash}Xrrr',row(['Thang đo','Baseline','Đề xuất','Đề xuất + rerank']),body,
      r'Ô trống được dành cho Baseline seed 43 và kiểm định tương ứng khi có kết quả. Không thay bằng Baseline seed 42. $b$: câu hết cờ CHAIR; $c$: câu mới có cờ. Kiểm định Full--rerank dùng hai đầu ra của cùng checkpoint; $p$ hai phía, chưa hiệu chỉnh với các cặp còn thiếu.')

# 3. Detector overlap cohorts, CIDEr retains original TEST IDF.
metrics=csvread('experiments/detector_overlap_subsets/METRICS_BY_SPLIT.csv')
lookup={(x['arm'],x['group'],x['metric']):float(x['point']) for x in metrics}
arms=[('baseline_ce42','Baseline CE42'),('m2_ce42','M2 CE42'),('full_ce42_d','Full CE42'),('full_ce42_dco','Full CE42 + DCO'),
      ('full_ce43_d','Full CE43 + D'),('full_ce43_dc','Full CE43 + DC'),('full_ce43_dco','Full CE43 + DCO'),
      ('full_scst43_d','Full SCST43 + D'),('full_scst43_dc','Full SCST43 + DC'),('full_scst43_dco','Full SCST43 + DCO')]
body=''
for arm,label in arms:
    body+=row([label]+[num(lookup[(arm,g,m)]) for g in ['val2017','train2017'] for m in ['CIDEr_x100','CHAIRs_percent','CHAIRi_percent']])
body+=r'\midrule\multicolumn{7}{l}{\textit{Chênh lệch CHAIRs và kiểm định trong từng nhóm}} \\'+'\n'
sub=csvread('experiments/detector_overlap_subsets/MCNEMAR_2B.csv')
for comp,label in [('M3_CE42','Full − M2, CE42'),('O_CE43','DCO − DC, CE43'),('O_SCST43','DCO − DC, SCST43')]:
    a=next(x for x in sub if x['comparison']==comp and x['group']=='val2017')
    b=next(x for x in sub if x['comparison']==comp and x['group']=='train2017')
    body+=row([label, num(float(a['delta_pp'])),r'\multicolumn{2}{c}{'+r'$p='+num(float(a['p_Holm6']),3)+'$}',num(float(b['delta_pp'])),r'\multicolumn{2}{c}{'+ (r'$p<10^{-9}$' if float(b['p_Holm6'])<1e-9 else '$p='+num(float(b['p_Holm6']),3)+'$')+'}'])
header=r' & \multicolumn{3}{c}{Không giao train2017 (593 ảnh)} & \multicolumn{3}{c}{Giao train2017 (4.407 ảnh)} \\'+'\n'+row(['Cấu hình','CIDEr','CHAIRs','CHAIRi','CIDEr','CHAIRs','CHAIRi'])
table('table_overlap.tex','Kết quả theo mức giao với tập huấn luyện detector.','tab:overlap',r'>{\raggedright\arraybackslash}Xrrrrrr',header,body,
      r'CHAIRs/i theo \%; $p$ sau Holm cho sáu kiểm định phân nhóm. 593 ảnh thuộc val2017, không phải tập độc lập hoàn toàn với quá trình phát triển detector. CIDEr được tổng hợp từ điểm từng ảnh với IDF TEST5000 cố định. Các nhóm có thể khác phân bố nội dung.')

# 4. Architectural ablations and coverage; no fabricated zero-text coverage.
body=''
for line in (OLD/'table_ablation.tex').read_text(encoding='utf-8').splitlines():
    if ' & ' in line and not line.startswith('Thang đo'):body+=line+'\n'
coverage=csvread('experiments/object_coverage/METRICS.csv')
cov={x['arm']:x for x in coverage if x['group']=='TEST5000'}
body+=r'\midrule'+'\n'+row(['Số đối tượng/câu',num(float(cov['baseline_ce42']['mentions_per_caption']),3),num(float(cov['m2_ce42']['mentions_per_caption']),3),'',num(float(cov['full_ce42']['mentions_per_caption']),3)])
body+=row([r'Recall đối tượng (\%)',num(float(cov['baseline_ce42']['recall_micro_percent'])),num(float(cov['m2_ce42']['recall_micro_percent'])),'',num(float(cov['full_ce42']['recall_micro_percent']))])
body+=r'\midrule\multicolumn{5}{l}{\textit{McNemar chính xác so với Full}} \\'+'\n'
arch=read('experiments/detector_overlap_subsets/MCNEMAR_ARCHITECTURE.json')['rows']
body+=row([r'$b/c$',str(arch[0]['b'])+'/'+str(arch[0]['c']),str(arch[1]['b'])+'/'+str(arch[1]['c']),'',''])
body+=row([r'$p$ sau Holm3',num(arch[0]['p_Holm3'],5),num(arch[1]['p_Holm3'],5),'',''])
table('table_ablation.tex','Ảnh hưởng thành phần và độ bao phủ sau CE, seed 42.','tab:ablation',r'>{\raggedright\arraybackslash}Xrrrr',row(['Thang đo','Baseline','M2','M2 + M3, zero-text','M2 + M3']),body,
      r'Zero-text giữ M3, ROI và hình học; đặt embedding prompt bằng 0 trong huấn luyện và suy luận. $b/c$ và $p$ chỉ báo cáo cho các cặp đã kiểm định. Recall dùng tập lớp đối tượng COCO hỗ trợ theo CHAIR; số đối tượng/câu là số lần nhắc lớp, không phải số thực thể vật lý. Ô trống: chưa có phân tích tương ứng.')

# 5. Seven policies, plus exact VALID confirmation without retroactive provenance claims.
seven=read('experiments/rerank_component_ablation/RESULT_SEVEN_V226.json')
stages=seven['rows'] if 'rows' in seven else seven.get('metrics',seven.get('results'))
if stages is None:
    stages={k:seven[k] for k in ['CE43','SCST2_43']}
body=''
for policy in ['D','C','O','DC','DO','CO','DCO']:
    values=[]
    for stage in ['CE43','SCST2_43']:
        m=stages[stage][policy]
        values += [num(100*m[k]) for k in ['BLEU_4','CIDEr','CHAIRs','CHAIRi']]
    body+=row([policy]+values)
head=r' & \multicolumn{4}{c}{Sau CE, seed 43} & \multicolumn{4}{c}{Sau SCST, seed 43} \\'+'\n'+row(['Tín hiệu','BLEU-4','CIDEr','CHAIRs','CHAIRi','BLEU-4','CIDEr','CHAIRs','CHAIRi'])
table('table_rerank.tex','Bảy tổ hợp tín hiệu lựa chọn trên cùng các ứng viên.','tab:rerank-components',r'>{\raggedright\arraybackslash}Xrrrrrrrr',head,body,
      r'$D$: decoder, $C$: CLIP, $O$: nhất quán đối tượng. Mỗi nhánh dùng hệ số gốc $(0{,}3;0{,}4;0{,}3)$ rồi chuẩn hóa tổng hệ số các tín hiệu được giữ về 1. CHAIRs/i theo \%; không tối ưu lại từng tổ hợp trên TEST.')

# VALID panel is unnumbered under Table 5, preserving seven main tables.
check=csvread('experiments/current_valid_weight_grid/CHECK_V229.csv')
body=''
for stage,label in [('CE43','CE'),('SCST2_43','SCST')]:
    for pol in ['original','DO']:
        x=next(x for x in check if x['arm']==stage and x['policy']==pol)
        body+=row([label,'0,3 / 0,4 / 0,3' if pol=='original' else '0,5 / 0 / 0,5']+[num(float(x[k])) for k in ['CIDEr','CHAIRs','CHAIRi','Recall']])
write('valid_panel.tex',r'\begin{center}\small\textit{Bổ sung Bảng~\ref{tab:rerank-components}: xác minh trọng số trên CHECK3000.}\par\smallskip'+
      r'\begin{tabular}{llrrrr}\toprule'+'\n'+row(['Checkpoint','D / C / O','CIDEr','CHAIRs','CHAIRi','Recall'])+r'\midrule'+'\n'+body+r'\bottomrule\end{tabular}\end{center}'+'\n')

# 6. Three-seed mean/sample SD; baseline and M2 remain blank until TEST completed.
seedrows=[]
for name in ['CSA_PER_CAPTION_XE10_THREE_SEEDS_TEST_RESULT.json','CSA_PER_CAPTION_XE10_THREE_SEEDS_RERANK_TEST_RESULT.json']:
    source=read('experiments/clip_patch_baseline/'+name)
    seedrows.append(source)
def meanstd(source,key):
    import statistics
    values=[float((r['policies']['clip_object_fixed'] if 'policies' in r else r)[key]) for r in source['rows']]
    return num(statistics.mean(values))+r' $\pm$ '+num(statistics.stdev(values))
body=row(['Baseline','','','',''])+row(['M2','','','',''])
for label,source in zip(['Full','Full + rerank'],seedrows):body+=row([label]+[meanstd(source,k) for k in ['BLEU_4','CIDEr','CHAIRs','CHAIRi']])
table('table_seeds.tex','Trung bình và độ lệch chuẩn mẫu trên ba seed sau CE.','tab:seeds',r'>{\raggedright\arraybackslash}Xrrrr',row(['Cấu hình','BLEU-4','CIDEr','CHAIRs','CHAIRi']),body,
      r'Seed 42, 43, 44; $\pm$ là độ lệch chuẩn giữa các lần huấn luyện, không phải khoảng tin cậy. Các ô Baseline và M2 dành cho kết quả TEST đủ ba seed. Không thay bằng điểm VALID hoặc trung bình của số seed ít hơn.')

# 7. Cost: only actual observed timings, with provenance in column labels/notes.
body=row(['Baseline','29,55','','5,65','','',''])+row(['M2','49,24','','','','',''])+row(['Full','53,18','','','6,29','197,80','93,71'])
table('table_cost.tex','Quy mô và chi phí tính toán đã ghi nhận.','tab:cost',r'>{\raggedright\arraybackslash}Xrrrrrr',row(['Cấu hình',r'$\theta$ (M)','GFLOPs','CE (giờ)','SCST (giờ)','Decode (s)','CLIP (s)']),body,
      r'Tham số chỉ tính phần có thể học. CE Baseline là worker seed 43, 10 epoch, chưa gồm thiết lập/chấm điểm. SCST Full là tổng hai epoch seed 43; decode là thời gian worker dài nhất trên TEST5000, beam 5; CLIP là worker dài nhất tính điểm ứng viên. Các lượt khác phiên nên không phải benchmark tốc độ cùng điều kiện. FLOPs, độ trễ toàn hệ thống và các chi phí chưa đo để trống.')

INTRO=r'''
\section{Giới thiệu}
Chú thích ảnh là bài toán sinh mô tả bằng ngôn ngữ tự nhiên từ nội dung thị giác, với các ứng dụng trong tiếp cận thông tin, tìm kiếm và tổ chức dữ liệu đa phương tiện~\cite{caption_survey}. Bên cạnh tính lưu loát, mô tả cần phản ánh đúng các đối tượng xuất hiện trong ảnh. Một câu có thể phù hợp với bối cảnh chung nhưng vẫn nhắc đến đối tượng không tồn tại; hiện tượng này được gọi là ảo giác đối tượng~\cite{chair}. Trong các ứng dụng hỗ trợ người dùng hiểu nội dung ảnh, một danh từ sai có thể làm thay đổi cách diễn giải toàn bộ cảnh. Vì vậy, đánh giá mô hình cần xét đồng thời chất lượng chú thích và mức độ trung thực với bằng chứng thị giác.

Transformer~\cite{transformer,m2transformer} cho phép kết hợp thông tin giữa các vị trí ảnh và các từ trong câu, trong khi CLIP~\cite{clip} cung cấp biểu diễn ảnh–văn bản được học từ dữ liệu quy mô lớn. Tuy nhiên, khả năng sinh câu hợp ngữ cảnh không đồng nghĩa với việc từng đối tượng đều có bằng chứng trong ảnh. Kiến thức ngôn ngữ và thống kê đồng xuất hiện có thể khiến mô hình dự đoán một vật thể quen thuộc với cảnh, ngay cả khi chi tiết thị giác tương ứng còn yếu. Vấn đề đặt ra là đưa thông tin ngữ nghĩa vào quá trình giải mã sao cho thông tin đó được liên kết với vị trí ảnh phù hợp.

Các hướng dùng prompt và truy xuất đã cải thiện khả năng khai thác ngữ nghĩa. SmallCap~\cite{smallcap} đưa các chú thích truy hồi vào mô hình ngôn ngữ; ViPCap~\cite{vipcap} chuyển thông tin văn bản truy hồi thành prompt thị giác. RORPCap~\cite{rorpcap} tổ chức các từ chỉ đối tượng và quan hệ thành prompt, còn RACap~\cite{racap} khai thác cấu trúc quan hệ trong văn bản truy hồi. Ở hướng tăng cường biểu diễn ảnh, OSIC~\cite{osic} nghiên cứu mô hình chú thích một giai đoạn, trong khi VRST~\cite{vrst} chú trọng quan hệ không gian. Những công trình này cho thấy thông tin bổ sung cần được tổ chức phù hợp với đặc trưng thị giác; riêng việc tăng điểm tương đồng với chú thích tham chiếu chưa trả lời đầy đủ câu hỏi mô hình có giảm nhắc đến đối tượng không hiện diện hay không.

Các nghiên cứu về ảo giác cũng phân biệt hai mục tiêu trên. Rohrbach và cộng sự~\cite{chair} đưa ra CHAIR để đo lỗi đối tượng; Biten và cộng sự~\cite{biten} xem xét thiên lệch đồng xuất hiện trong dữ liệu. Dai và cộng sự~\cite{dai} phân tích vai trò biểu diễn ảnh và căn chỉnh ảnh–văn bản, còn Petryk và cộng sự~\cite{tlc} dùng độ tin cậy ở mức token để đánh giá và lựa chọn câu. MOCHa~\cite{mocha} mở rộng bài toán sang ảo giác từ vựng mở thông qua tối ưu nhiều mục tiêu. Các hướng tiếp cận này đặt ra yêu cầu vừa giảm thông tin sai, vừa duy trì lượng nội dung hữu ích trong mô tả.

Bài báo nghiên cứu cách kết hợp đặc trưng thị giác, biểu diễn ngữ nghĩa danh từ–động từ và prompt đối tượng–quan hệ riêng ảnh trong một hệ thống Transformer. Thông tin prompt được ghép với đặc trưng vùng và hình học để tạo các slot ngữ nghĩa. Chú ý chéo có mặt nạ giới hạn các patch được nhận thông tin từ từng slot, trước khi hai bộ nhớ đối tượng và quan hệ được đưa vào decoder. Ở đầu ra, hệ thống lựa chọn trong năm ứng viên bằng ba tín hiệu: xác suất sinh của decoder, độ phù hợp ảnh–văn bản và tính nhất quán với các đối tượng phát hiện. Cơ chế đầu vào và cơ chế lựa chọn được đánh giá riêng bằng đối chứng thành phần, thay vì coi điểm số cuối cùng là bằng chứng cho mọi thành phần.

Ba đóng góp của nghiên cứu gồm:
\begin{itemize}\setlength{\itemsep}{2pt}
\item Tổ chức prompt đối tượng–quan hệ thành các slot kết hợp ngôn ngữ, đặc trưng ROI và hình học; dùng liên kết prompt–vùng để ràng buộc phép cập nhật hai bộ nhớ thị giác trước giải mã.
\item Xây dựng cơ chế lựa chọn chú thích kết hợp điểm decoder, ảnh–văn bản và nhất quán đối tượng; phân tích vai trò từng tín hiệu trên cùng tập ứng viên và sự đánh đổi giữa chất lượng, ảo giác và độ bao phủ.
\item Thực hiện đánh giá trên MS COCO với đối chứng cùng cấu trúc decoder, ablation thành phần, nhiều seed của mô hình đầy đủ và kiểm định theo ảnh; phân tích riêng hai nhóm ảnh theo mức giao với tập huấn luyện detector để làm rõ phạm vi bằng chứng.
\end{itemize}
Phần II tổng quan các hướng liên quan; Phần III trình bày phương pháp; Phần IV mô tả thiết lập và phân tích thực nghiệm; Phần V kết luận và thảo luận hướng phát triển.

\section{Công trình liên quan}
\subsection{Chú thích ảnh dựa trên Transformer và CLIP}
Kiến trúc encoder–decoder biểu diễn ảnh thành một tập véc-tơ, sau đó sinh câu theo từng token. Cơ chế chú ý của Transformer~\cite{transformer} cho phép decoder truy cập các vị trí ảnh tùy theo phần câu đã sinh. Meshed-Memory Transformer~\cite{m2transformer} khai thác các kết nối và bộ nhớ trong mô hình chú thích ảnh, cho thấy cấu trúc truyền thông tin có vai trò bên cạnh chất lượng đặc trưng đầu vào. Vision Transformer~\cite{vit} biểu diễn ảnh bằng các patch; CLIP~\cite{clip} đưa ảnh và văn bản vào không gian biểu diễn hỗ trợ so khớp xuyên phương thức. Trong nghiên cứu này, đặc trưng patch CLIP được giữ cố định, còn phép chiếu, các khối kết hợp và decoder được học trên dữ liệu chú thích.

OSIC~\cite{osic} xây dựng mô hình một giai đoạn với bộ mã hóa Swin Transformer. VRST~\cite{vrst} kết hợp đặc trưng lưới và đặc trưng vùng để mô hình hóa quan hệ không gian. Các công trình trong nước như OD-VR-Cap và RGTranCNet của Nguyễn Văn Thịnh và cộng sự~\cite{odvrcap,rgtrancnet} cũng nghiên cứu thông tin đối tượng, quan hệ và chú ý chéo trong sinh chú thích. Điểm tập trung của bài báo này là cách liên kết nội dung prompt riêng ảnh với ROI và giới hạn phạm vi cập nhật đặc trưng; kết quả được khảo sát cùng các độ đo ảo giác, bên cạnh các độ đo chất lượng câu.

\subsection{Prompt và truy xuất thông tin ngữ nghĩa}
SmallCap~\cite{smallcap} dùng các chú thích tìm được từ kho dữ liệu làm prompt cho decoder ngôn ngữ tiền huấn luyện, chỉ học một phần nhỏ tham số chú ý chéo. ViPCap~\cite{vipcap} khai thác văn bản truy hồi ở phía biểu diễn thị giác thông qua lấy mẫu đặc trưng và lựa chọn theo patch. Hai phương pháp cung cấp ngữ nghĩa từ các ảnh liên quan mà không yêu cầu chú thích tham chiếu của ảnh đang được suy luận. Tuy vậy, văn bản truy hồi vẫn có thể mang chi tiết chỉ đúng với ảnh nguồn.

RORPCap~\cite{rorpcap} rút các từ chỉ đối tượng và quan hệ, kết hợp prompt với đặc trưng ánh xạ qua mạng Mamba rồi đưa vào GPT-2. RACap~\cite{racap} trích bộ chủ thể–vị ngữ–đối tượng–môi trường từ văn bản truy hồi, kết hợp với các slot thị giác để bổ sung biểu diễn quan hệ. Cả hai minh họa lợi ích của việc tổ chức ngữ nghĩa thay vì chỉ ghép câu truy hồi nguyên vẹn. Bài báo này không truy hồi nguyên câu khi suy luận: một nguồn ngữ nghĩa toàn cục được xây dựng từ TRAIN, còn prompt riêng ảnh được tạo từ dự đoán đối tượng và tương tác. ROI xác định cả đặc trưng vùng trong slot lẫn các patch được phép nhận cập nhật. Khác biệt này được đánh giá trong phạm vi hệ thống cụ thể, không được diễn giải như bằng chứng ưu thế tuyệt đối so với các mô hình truy xuất.

\subsection{Ảo giác đối tượng và lựa chọn chú thích}
CHAIR~\cite{chair} đối chiếu đối tượng được nhắc trong câu với chú giải ảnh để đo lỗi ở mức câu và mức lần nhắc. Biten và cộng sự~\cite{biten} dùng tăng cường dữ liệu để giảm ảnh hưởng của thống kê đồng xuất hiện. Dai và cộng sự~\cite{dai} khảo sát đặc trưng thị giác và mục tiêu tiền huấn luyện, nhấn mạnh vai trò căn chỉnh mức token. Các kết quả đó cho thấy khả năng nhận diện đúng đối tượng không thể chỉ được suy ra từ độ trôi chảy hoặc điểm CIDEr.

TLC của Petryk và cộng sự~\cite{tlc} đánh giá tính đúng của chú thích bằng độ tin cậy mức token, có thể dùng để chọn lại ứng viên. MOCHa~\cite{mocha} kết hợp mục tiêu về tính trung thực và mức đầy đủ trong học tăng cường, đồng thời đưa ra OpenCHAIR cho từ vựng mở. Bài báo này dùng lựa chọn sau giải mã với tín hiệu ảnh–văn bản và detector. Tín hiệu detector có thể thiếu hoặc sai, nên chỉ đóng vai trò hỗ trợ; CHAIR không được xem là phép đo đầy đủ cho mọi lỗi thuộc tính và quan hệ. Phân tích độ bao phủ và giao ảnh detector được dùng để tránh diễn giải mức CHAIR thấp như lợi ích vô điều kiện.
'''

ALGORITHMS=r'''
\begin{algorithm}[H]\small
\caption{Huấn luyện mô hình với CE và beam SCST}\label{alg:train}
\begin{algorithmic}[1]
\Require TRAIN, VALID; đặc trưng ảnh và prompt đã lưu; ngân hàng từ M1
\Ensure Checkpoint CE tốt nhất trên VALID và checkpoint SCST cuối epoch 2
\State Khởi tạo phép chiếu, M2, M3 và decoder; giữ cố định CLIP và detector
\For{$e=1,\ldots,10$}
\For{mỗi lô ảnh–chú thích thuộc TRAIN}
\State Tạo hai bộ nhớ qua M2, cập nhật bằng các slot và mặt nạ M3
\State Dùng chú thích dịch phải, tính CE trên token đích và cập nhật tham số
\EndFor
\State Giải mã VALID; lưu checkpoint nếu CIDEr cao hơn mốc tốt nhất
\EndFor
\State Nạp checkpoint CE đã chọn; khởi tạo tối ưu SCST
\For{$e=1,2$}
\For{mỗi lô ảnh thuộc TRAIN}
\State Sinh 5 beam; tính phần thưởng CIDEr-D so với tham chiếu TRAIN
\State Lấy phần thưởng trung bình 5 beam làm baseline
\State Cập nhật theo (\ref{eq:scst}); không cộng CE hoặc thưởng đối tượng
\EndFor
\State Lưu checkpoint, optimizer và trạng thái ngẫu nhiên
\EndFor
\end{algorithmic}
\end{algorithm}

\begin{algorithm}[H]\small
\caption{Sinh và lựa chọn chú thích}\label{alg:infer}
\begin{algorithmic}[1]
\Require Ảnh $I$, ngân hàng M1, trọng số mô hình; không dùng tham chiếu ảnh $I$
\Ensure Chú thích cuối $\hat y$
\State Mã hóa patch CLIP, bỏ CLS và chiếu về 512 chiều
\State Qua M2 để tạo $V_o,V_r$
\State Tạo prompt, mã hóa văn bản và ghép UPT–YOLO để xác định liên kết ROI
\State Lấy đặc trưng ROI từ $V_o$; ghép ngôn ngữ, vùng và hình học thành slot
\State Dùng mặt nạ M3 cập nhật $V_o,V_r$ thành $V'_o,V'_r$
\State Decoder sinh 5 beam, tối đa 20 token mới mỗi câu
\State Tính $D,C,O$ cho từng ứng viên; chuẩn hóa $D,C$ trong ảnh
\State Chọn câu cực đại theo (\ref{eq:rerank}); nếu hòa, ưu tiên thứ hạng beam
\end{algorithmic}
\end{algorithm}
'''

EXPERIMENTS=r'''
\section{Thực nghiệm và kết quả}
\subsection{Dữ liệu và phân chia đánh giá}
Thực nghiệm sử dụng MS COCO~\cite{coco} theo bộ chia Karpathy~\cite{karpathy}: 113.287 ảnh TRAIN, 5.000 ảnh VALID và 5.000 ảnh TEST. TRAIN bao gồm các ảnh được đánh dấu train và restval trong bộ chia. Từ vựng 10.000 mục và ngân hàng danh từ–động từ chỉ được xây dựng từ chú thích TRAIN. Chú thích tham chiếu VALID được dùng chấm điểm và chọn checkpoint; tham chiếu TEST chỉ dùng đánh giá, không được đưa vào prompt hoặc lựa chọn ứng viên.

Khảo sát trọng số lựa chọn sử dụng hai phần không giao nhau của VALID: TUNE gồm 2.000 ảnh và CHECK gồm 3.000 ảnh. Lượt xác minh hiện tại khảo sát 66 bộ trọng số với bước 0,1 trên simplex ba tín hiệu. Tiêu chí giữ cấu hình xét đồng thời CIDEr, CHAIRs, CHAIRi và recall đối tượng ở cả checkpoint CE lẫn SCST. CHECK được đánh giá sau khi khóa lựa chọn từ TUNE. Đây là kiểm tra hồi cứu trên VALID sau khi đã quan sát các báo cáo TEST, không được xem là bằng chứng độc lập về thời điểm chọn trọng số ban đầu.

YOLOv8m dùng trọng số COCO huấn luyện sẵn, không fine-tune trong dự án~\cite{yolo}. Đối chiếu mã ảnh cho thấy 4.407/5.000 ảnh Karpathy TEST nằm trong train2017 của detector, 593 ảnh còn lại thuộc val2017. Bài báo báo cáo riêng hai nhóm này. Nhóm 593 ảnh không giao với tập huấn luyện train2017, nhưng vẫn là tập validation của detector; vì thế không được gọi là tập hoàn toàn chưa từng được dùng trong quá trình phát triển toàn hệ thống. Việc giao ảnh detector không đồng nghĩa decoder được học chú thích TEST, song giới hạn tuyên bố về khả năng khái quát độc lập của tín hiệu đối tượng.

\subsection{Cài đặt và quy tắc chọn mô hình}
Các cấu hình CE dùng cùng decoder ba lớp, tám head, chiều 512, FFN 2048 và dropout 0,2. Baseline giữ phép chiếu thị giác và decoder hai nhánh, trong đó cả hai nhánh truy cập cùng bộ nhớ $V$; M2 thêm các khối ngữ nghĩa; Full thêm M3 với prompt và liên kết ROI. Các cấu hình giữ cùng số lớp decoder nhưng tổng tham số khác nhau. Ablation zero-text giữ nguyên M3, ROI và hình học, đặt các véc-tơ prompt bằng 0 cả khi học và khi đánh giá.

CE chạy 10 epoch trên 566.747 cặp ảnh–chú thích mỗi epoch, dùng Adam, kích thước lô toàn cục 32 trên hai GPU Tesla T4, DDP qua Accelerate và FP32. Tốc độ học tăng từ $8\times10^{-6}$ lên $10^{-4}$ trong epoch đầu, sau đó giảm theo cosine về $10^{-5}$. Checkpoint là epoch có CIDEr VALID cao nhất; nếu bằng nhau, giữ epoch sớm hơn. Đặc trưng CLIP được lưu FP16 theo ảnh, chuyển sang FP32 khi đọc; các bộ mã hóa cố định không được tính lại trong mỗi lần cập nhật.

SCST giữ nguyên kiến trúc đã học CE, dùng Adam với tốc độ học $4\times10^{-6}$ và betas $(0{,}9;0{,}99)$. Mỗi epoch đi qua toàn bộ 113.287 ảnh TRAIN với 3.541 lần cập nhật; hai epoch có 7.082 lần. Năm beam, giới hạn 20 token và baseline phần thưởng trung bình được giữ cố định. Đối chứng chính sau SCST được bố trí cùng seed 43; kết quả Baseline tương ứng còn thiếu nên các ô liên quan được để trống trong Bảng~\ref{tab:scst}.

Các đầu ra và bộ chấm nội bộ dùng cùng 5.000 mã ảnh TEST. TEST đã được quan sát qua các lần báo cáo tuần trong quá trình phát triển. Bài báo phân biệt mục đích báo cáo này với việc lựa chọn checkpoint bằng VALID; tuy nhiên, các kết quả hiện tại không phải đánh giá trên một tập giữ kín hoàn toàn xuyên suốt quá trình nghiên cứu. Các công trình công bố chỉ được đối chiếu như bối cảnh, vì khác bộ mã hóa, dữ liệu tiền huấn luyện và ngân sách học.

\subsection{Độ đo và phân tích thống kê}
Chất lượng chú thích được đo bằng BLEU~\cite{bleu}, METEOR~\cite{meteor}, ROUGE-L~\cite{rouge}, CIDEr~\cite{cider} và SPICE~\cite{spice}. Các điểm được nhân 100 khi trình bày. CIDEr đánh giá độ tương đồng với nhiều tham chiếu bằng trọng số TF–IDF của các n-gram; SPICE đối chiếu nội dung ngữ nghĩa. Một câu đạt điểm cao vẫn có thể nhắc đến đối tượng không được ảnh hỗ trợ, nên các độ đo chất lượng không thay thế đánh giá ảo giác.

CHAIRs là tỷ lệ câu có ít nhất một đối tượng bị gắn cờ; CHAIRi là tỷ lệ lần nhắc đối tượng bị gắn cờ trên tổng số lần nhắc~\cite{chair}. Bộ quy tắc nhận diện và đồng nghĩa COCO được giữ thống nhất giữa các cấu hình. Độ bao phủ được đo thêm bằng số lần nhắc lớp đối tượng trung bình mỗi câu và recall vi mô của các lớp được chú giải hỗ trợ. Recall dùng hợp các lớp từ instance annotation và chú thích tham chiếu; 34 ảnh không có lớp mục tiêu được loại khỏi recall trung bình theo ảnh, nhưng vẫn nằm trong các độ đo toàn tập. Số lần nhắc không đồng nhất với số thực thể vật lý.

Với hai đầu ra trên cùng ảnh, McNemar chính xác~\cite{mcnemar} dùng số ảnh $b$ chuyển từ có cờ sang không cờ và $c$ chuyển ngược lại. Giá trị $p$ hai phía được tính từ phân phối nhị thức với $b+c$ phép thử và xác suất 0,5; Holm được áp dụng trong từng họ kiểm định đã báo cáo. Khoảng tin cậy chênh lệch dùng 100.000 mẫu bootstrap ghép cặp theo ảnh. Trong phân tích nhóm 593/4.407, CIDEr giữ IDF TEST5000; CHAIRi được tính từ tỷ số tổng số lần nhắc. Bootstrap theo ảnh và McNemar mô tả biến thiên của đầu ra cố định, không thay thế biến thiên giữa các lần huấn luyện.

\subsection{Kết quả thực nghiệm}
\subsubsection{Kết quả định lượng}
\paragraph{Đối chiếu công trình công bố.}
\input{table_published.tex}
Sau CE, cấu hình đề xuất đạt 121,64 CIDEr, nằm giữa các kết quả RORPCap 120,5 và ViPCap 122,9; RACap, OSIC và VRST lần lượt báo cáo 123,0, 124,2 và 125,0. SmallCap dùng 7 triệu tham số học và đạt 119,7 CIDEr, trong khi phương pháp hiện tại có 53,18 triệu tham số học. Vì vậy, kết quả không cho thấy ưu thế về độ gọn so với các mô hình prompt nhẹ. Phân tích trong cùng hệ thống mới là cơ sở khảo sát đóng góp của các khối bổ sung.

Sau hai epoch SCST, Full đạt 132,55 CIDEr và 132,85 sau xếp hạng lại. Các giá trị này thấp hơn các hàng SCST của OSIC và VRST; lịch CE/SCST tương ứng là 15/15 và 20/30 epoch, so với 10/2 của nghiên cứu này. Chênh lệch lịch học chỉ là yếu tố thiết lập, không chứng minh mô hình hiện tại sẽ đạt cùng điểm nếu học lâu hơn. Những ô CHAIR còn trống ở các công trình công bố không được suy ra từ CIDEr hoặc từ kết quả của một mô hình khác.

\paragraph{So sánh trong cùng hệ thống.}
\input{table_scst.tex}
Trên Full seed 43, CE đạt 121,98 CIDEr và CHAIRs 4,06\%; sau một và hai epoch SCST, CIDEr tăng lần lượt lên 129,61 và 132,55, trong khi CHAIRs tăng lên 5,06\% và 5,42\%. SCST tối ưu chất lượng theo phần thưởng CIDEr, không trực tiếp tối ưu CHAIR. Do đó, mức tăng CIDEr không được diễn giải là mức tăng tương ứng về tính trung thực đối tượng.

Rerank trên checkpoint SCST epoch 2 đưa CHAIRs từ 5,42\% xuống 4,04\% và CHAIRi từ 3,56\% xuống 2,69\%, đồng thời CIDEr tăng từ 132,55 lên 132,85. Có 94 câu hết cờ CHAIR và 25 câu mới có cờ, giảm ròng 69 câu trong 5.000 ảnh. BLEU-4 giảm từ 40,36 xuống 40,04; vì vậy, lựa chọn sau giải mã không cải thiện đồng thời mọi độ đo. Phép so sánh Baseline–Full sau SCST cùng seed chưa có đầy đủ kết quả và chưa được kết luận ở đây.

\paragraph{Phân tích theo giao ảnh detector.}
\input{table_overlap.tex}
Ở nhóm 593 ảnh, Full CE seed 42 giảm CHAIRs từ 4,89\% của M2 xuống 3,88\%, nhưng khoảng tin cậy 95\% của chênh lệch là $[-2{,}530;0{,}506]$ điểm phần trăm. McNemar có $p=0{,}263$ trước hiệu chỉnh. Ở nhóm 4.407 ảnh, mức giảm là 0,703 điểm phần trăm; $p=0{,}0368$ trước và 0,1472 sau Holm trong họ sáu kiểm định phân nhóm. Kết quả toàn tập và từng nhóm có độ mạnh bằng chứng khác nhau, không thể thay thế cho nhau.

Với việc bổ sung $O$ vào $D+C$, cả CE và SCST trên 593 ảnh đều có $b=5,c=1$, giảm 0,675 điểm phần trăm CHAIRs; $p$ chính xác bằng 0,21875. Hai khoảng tin cậy cùng bằng $[-1{,}518;0]$ vì cùng cỡ mẫu và cùng số chuyển trạng thái, dù các mã ảnh bất đồng khác nhau. Trên nhóm 4.407 ảnh, mức giảm CHAIRs là 0,953 điểm phần trăm ở CE và 0,930 ở SCST, vẫn có ý nghĩa sau Holm. Khoảng tin cậy chênh lệch CIDEr và CHAIRi trên 593 ảnh chứa 0. Chưa có đủ bằng chứng để khẳng định lợi ích giảm ảo giác của $O$ khái quát độc lập với detector; cũng chưa thể kết luận lợi ích chỉ xuất phát từ giao ảnh, vì kiểm tra tương tác giữa hai nhóm chưa rõ ràng.

\subsubsection{Kết quả định tính}
Các ví dụ ở Hình~\ref{fig:qual-ce} và Hình~\ref{fig:qual-rr} được chọn để minh họa cả cải thiện lẫn thất bại. Chú thích tiếng Anh được giữ nguyên từ đầu ra đã lưu. Các ví dụ không phải mẫu đánh giá người được lấy ngẫu nhiên và không thay thế kết quả định lượng.
@@QUALITATIVE@@

\subsection{Đánh giá ảnh hưởng của các thành phần}
\paragraph{M2, M3 và nội dung prompt.}
\input{table_ablation.tex}
Sau CE với cùng seed 42, Baseline, M2 và Full lần lượt đạt 119,96, 121,41 và 121,64 CIDEr. CHAIRs giảm tương ứng từ 5,22\% xuống 4,70\% và 3,96\%. So với Baseline, Full giảm ròng 63 câu có cờ; so với M2, giảm ròng 37 câu. Hai so sánh có $p$ McNemar sau Holm3 lần lượt bằng 0,000347 và 0,016685. Đây là bằng chứng theo ảnh cho các đầu ra đã đánh giá, với điều kiện Full có nhiều tham số hơn. Riêng M3 bổ sung 3.944.448 tham số, nên không thể quy toàn bộ chênh lệch cho mặt nạ hoặc cho chữ trong prompt.

M2 cao hơn Full ở BLEU-4, METEOR và SPICE. Cấu hình zero-text đạt 121,18 CIDEr và CHAIRs 4,52\%; Full tăng 0,458 CIDEr và giảm 0,56 điểm phần trăm CHAIRs. Bootstrap Full–zero-text cho khoảng 95\% của CIDEr $[-1{,}005;1{,}938]$ và CHAIRs $[-1{,}120;0]$. Kết quả điểm có lợi cho prompt chữ, nhưng chưa xác lập chắc chắn hiệu quả riêng của thành phần ngôn ngữ. Cũng chưa có ablation chỉ bỏ mặt nạ trong khi giữ nguyên prompt, ROI và hình học.

Số đối tượng trung bình mỗi câu của Baseline, M2 và Full xấp xỉ 1,460, 1,469 và 1,463; recall tương ứng là 42,97\%, 43,45\% và 43,49\%. Full không giảm CHAIR bằng cách đơn thuần giảm số lần nhắc đối tượng so với M2 hoặc Baseline. Kết luận này dựa trên thống kê toàn tập, không bảo đảm từng câu đã đầy đủ hoặc từng đối tượng đã được định vị đúng.

\paragraph{Các tín hiệu xếp hạng lại.}
\input{table_rerank.tex}
Sau CE, $D+C$ có CIDEr cao nhất trong bảy chính sách, nhưng CHAIRs tăng từ 4,06\% của $D$ lên 4,58\%. Thêm $O$ thành $D+C+O$ giảm CHAIRs xuống 3,66\% và giảm nhẹ CIDEr từ 124,46 xuống 124,36. Sau SCST, $D+C+O$ có CIDEr cao nhất, trong khi $D+O$ có BLEU-4 cao hơn và CHAIRs thấp hơn. Vì vậy, không có cơ sở kết luận mọi tín hiệu đều cải thiện độc lập hoặc tổ hợp ba tín hiệu vượt trội trên mọi tiêu chí.

Trên cùng 25.000 ứng viên SCST, chuyển từ $D+C$ sang $D+C+O$ đổi chú thích ở 172 ảnh; 47 câu hết cờ và hai câu mới có cờ. CHAIRs giảm từ 4,94\% xuống 4,04\% và CIDEr tăng 0,346. McNemar toàn TEST cho $p=4{,}36\times10^{-12}$ trước hiệu chỉnh và $1{,}31\times10^{-11}$ sau Holm3 trong họ gồm Full–M2, $DC$–$DCO$ CE và $DC$–$DCO$ SCST. Với CE, số chuyển trạng thái là $49/3$ và $p$ sau hiệu chỉnh bằng $2{,}09\times10^{-11}$. Các kiểm định này áp dụng cho CHAIRs, không suy sang ý nghĩa thống kê của CIDEr.

Chỉ dùng $O$ đạt CHAIRs thấp nhất, 2,14\% ở CE và 2,52\% ở SCST. Tuy nhiên, số đối tượng/câu giảm từ 1,470 xuống 1,427 ở CE và từ 1,591 xuống 1,509 ở SCST; recall giảm 0,959 và 1,842 điểm phần trăm. CHAIRi cũng giảm nên tác động không chỉ do số lần nhắc ít hơn, nhưng việc mô tả thận trọng hơn vẫn là một phần đánh đổi. Với SCST $DCO$, recall 47,33\% gần mức 47,26\% của $D$, trong khi CHAIRs giảm 1,38 điểm phần trăm.

\input{valid_panel.tex}
Khảo sát 66 bộ trọng số trên TUNE2000 giữ lại $(0{,}3;0{,}4;0{,}3)$ là bộ duy nhất thỏa đồng thời các ràng buộc so với chính bộ gốc ở cả hai checkpoint. Nếu chỉ tối đa CIDEr trung bình và bỏ ràng buộc, bộ $(0{,}4;0{,}4;0{,}2)$ cao hơn trên TUNE nhưng làm CHAIRs/i tăng và recall giảm, nên không được giữ. CHECK3000 cho thấy $D+O$ giảm CHAIR nhưng thấp hơn bộ gốc 2,419 CIDEr ở CE và 0,884 ở SCST; recall cũng thấp hơn. Khảo sát xác nhận một lựa chọn cân bằng trong lưới đã xét, không chứng minh tối ưu toàn cục hoặc tái dựng thời điểm chọn ban đầu trước TEST.

\paragraph{Độ ổn định qua seed.}
\input{table_seeds.tex}
Trên ba seed 42, 43 và 44, Full sau CE đạt CIDEr $121{,}76\pm0{,}19$ và CHAIRs $4{,}17\pm0{,}28\%$; sau rerank đạt $124{,}88\pm0{,}46$ và $3{,}63\pm0{,}29\%$. Mỗi checkpoint được chọn riêng bằng CIDEr VALID. Cả ba seed cải thiện CIDEr và CHAIR sau lựa chọn, nhưng BLEU-4 trung bình giảm nhẹ. Các ô Baseline và M2 được để trống đến khi đủ TEST ba seed; vì thế chưa thể so sánh độ biến thiên giữa ba kiến trúc hoặc khẳng định lợi ích M3 ổn định qua nhiều lần huấn luyện.

\subsection{Chi phí tính toán}
\input{table_cost.tex}
So với Baseline, M2 thêm 19.685.864 tham số học; M3 thêm 3.944.448 tham số vào M2. Các bộ mã hóa CLIP, detector và ngân hàng cố định không tính trong số tham số học, nhưng vẫn tiêu tốn lưu trữ và chi phí trích đặc trưng ban đầu. M3 không làm thay đổi số patch hoặc chiều hai bộ nhớ đưa vào decoder. Vì vậy, phần tăng chi phí online chủ yếu đến từ xử lý slot và chú ý bổ sung, trong khi chi phí detector phụ thuộc việc dùng đặc trưng lưu sẵn hay suy luận từ ảnh mới.

Các thời gian hiện có ở Bảng~\ref{tab:cost} được ghi từ các phiên thực thi khác nhau và không gồm đầy đủ thời gian tải dữ liệu, tiền xử lý và chấm điểm. Rerank thêm chi phí tính CLIP cho ứng viên; lưu lại năm beam và các điểm cho phép khảo sát chính sách bằng CPU mà không sinh lại câu. GFLOPs và độ trễ đầu cuối chưa được đo nên để trống; không suy các giá trị đó từ số tham số hoặc từ thời gian worker. Việc so sánh chất lượng cần đồng thời xét phần tham số có thể học và toàn bộ thành phần cố định được huy động.

\section{Kết luận}
Bài báo trình bày mô hình chú thích ảnh kết hợp đặc trưng thị giác, các véc-tơ ngữ nghĩa danh từ–động từ và prompt đối tượng–quan hệ có liên kết ROI. M3 ghép thông tin chữ, vùng ảnh và hình học thành slot, cập nhật hai bộ nhớ qua chú ý chéo có mặt nạ; rerank lựa chọn đầu ra dựa trên ba tín hiệu bổ sung. Full CE seed 42 đạt 121,64 CIDEr và CHAIRs 3,96\%, so với 119,96 và 5,22\% của Baseline cùng cấu trúc decoder. Sau SCST và rerank, cấu hình seed 43 đạt 132,85 CIDEr và CHAIRs 4,04\%.

Các kết quả hỗ trợ lợi ích của cấu hình tích hợp trong phạm vi đã khảo sát, đồng thời cho thấy tăng CIDEr bằng SCST có thể đi kèm tăng ảo giác, và chỉ dùng điểm đối tượng có thể đánh đổi độ bao phủ. Bằng chứng trên nhóm 593 ảnh còn bất định; giao ảnh detector, khác số tham số và việc đã quan sát TEST cần được giữ khi diễn giải. So sánh SCST cùng seed, nhiều seed cho các nhánh đối chứng, ablation riêng mặt nạ và đánh giá trên tập chưa dùng trong phát triển là các phần cần hoàn thiện. CHAIR mới phản ánh lỗi đối tượng trong bộ lớp COCO; đánh giá thuộc tính, hành động và quan hệ cần tiêu chí bổ sung.
'''

old=(OLD/'main.tex').read_text(encoding='utf-8')
preamble=old[:old.index(r'\begin{document}')]
preamble=preamble.replace(r'\newcommand{\rr}{reranking}',r'\newcommand{\rr}{reranking}'+'\n'+r'\usepackage{float}\newcommand{\blank}{\phantom{00,00}}')
preamble+=r'''
\renewcommand{\thesubsubsection}{\thesubsection.\arabic{subsubsection}}
\titleformat{\paragraph}[block]{\fontsize{10}{12}\selectfont\bfseries}{}{0pt}{}
\titlespacing*{\paragraph}{0pt}{6pt}{2pt}
'''
front=old[old.index(r'\begin{document}'):old.index(r'\begin{abstract}')]
abstract=r'''\begin{abstract}
Chú thích ảnh cần mô tả nội dung chính đồng thời hạn chế nhắc đến đối tượng không xuất hiện trong ảnh. Bài báo trình bày phương pháp kết hợp đặc trưng thị giác với ngân hàng ngữ nghĩa và prompt đối tượng–quan hệ có ràng buộc vùng. Véc-tơ prompt, đặc trưng ROI và hình học được hợp nhất thành slot, bổ sung vào hai bộ nhớ đối tượng và quan hệ bằng chú ý chéo có mặt nạ. Transformer Decoder sinh năm chú thích ứng viên; đầu ra được lựa chọn bằng điểm decoder, độ phù hợp ảnh–văn bản và tính nhất quán đối tượng. Thực nghiệm trên MS COCO Karpathy cho thấy cấu hình sau hai epoch beam SCST và xếp hạng lại đạt CIDEr 132,85 và CHAIRs 4,04\%. Các đối chứng thành phần và phân tích độ bao phủ cho thấy lợi ích quan sát không chỉ được giải thích bằng việc giảm số đối tượng được nhắc đến. Tuy nhiên, mức cải thiện phụ thuộc chính sách lựa chọn, và bằng chứng trên nhóm ảnh không giao tập huấn luyện detector còn bất định. Kết quả hỗ trợ hướng kết hợp ngữ nghĩa gắn vùng và đánh giá nhiều tín hiệu để cân bằng chất lượng chú thích với lỗi đối tượng.
\end{abstract}
\noindent{\fontsize{9}{10.6}\selectfont\textbf{Từ khóa—}chú thích ảnh; Transformer; prompt đối tượng–quan hệ; căn chỉnh theo vùng; ảo giác đối tượng.\par}
'''
method=old[old.index(r'\section{Phương pháp đề xuất}'):old.index(r'\section{Thực nghiệm và kết quả}')]
method=method.replace('Mạng truyền thẳng nhiều lớp $f_a$','Mạng MLP $f_a$').replace('Nhiệt độ $\\tau=0{,}1$','Hệ số điều chỉnh softmax $\\tau=0{,}1$')
method=method.replace('spaCy \\texttt{en\\_core\\_web\\_sm}', 'Công cụ spaCy \\texttt{en\\_core\\_web\\_sm}')
method=method.replace('Bộ mã hóa CLIP ViT-B/16 được giữ',r'Bộ mã hóa CLIP ViT-B/16~\cite{clip} được giữ')
method=method.replace('UPT dự đoán',r'UPT~\cite{upt} dự đoán')
method=method.replace('theo CLIPScore là',r'theo CLIPScore~\cite{clipscore} là')
method=method.replace('sau đó tối ưu bằng beam SCST,',r'sau đó tối ưu bằng biến thể beam của SCST~\cite{scst},')
method=method.replace('không điều chỉnh theo TEST','không điều chỉnh theo từng ảnh TEST')
method+=ALGORITHMS+'\n'+r'\FloatBarrier'+'\n'
qual=old[old.index(r'\begin{figure}[H]',old.index(r'\subsection{Kết quả định tính}')):old.index(r'\subsection{Đánh giá ảnh hưởng của các thành phần}')]
body=EXPERIMENTS.replace('@@QUALITATIVE@@',qual)
main=preamble+front+abstract+INTRO+method+body+'\n'+r'\FloatBarrier\input{references.tex}'+'\n'+r'\end{document}'+'\n'
write('main.tex',main)

# References are explicit and ordered by first citation after expanding tables.
reference_text=(OLD/'references.tex').read_text(encoding='utf-8')
refs={m.group(1):m.group(2).strip() for m in re.finditer(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',reference_text,re.S)}
refs.update({
'rorpcap':r'J. Gu, T. Qin, Y. Pu và Z. Zhao. RORPCap: Retrieval-based Objects and Relations Prompt for Image Captioning. \emph{arXiv:2508.07318v1}, 2025. \url{https://arxiv.org/abs/2508.07318v1}.',
'racap':r'X. Long, H. Wang, Z. Song, K. Luo và H. Liu. RACap: Relation-Aware Prompting for Lightweight Retrieval-Augmented Image Captioning. \emph{arXiv:2509.15883v1}, 2025. \url{https://arxiv.org/abs/2509.15883v1}.',
'biten':r'A. F. Biten, L. Gomez và D. Karatzas. Let There Be a Clock on the Beach: Reducing Object Hallucination in Image Captioning. \emph{WACV}, 2022, tr. 1381--1390. \url{https://openaccess.thecvf.com/content/WACV2022/html/Biten_Let_There_Be_a_Clock_on_the_Beach_Reducing_Object_WACV_2022_paper.html}.',
'dai':r'W. Dai, Z. Liu, Z. Ji, D. Su và P. Fung. Plausible May Not Be Faithful: Probing Object Hallucination in Vision-Language Pre-training. \emph{EACL}, 2023, tr. 2136--2148. \url{https://aclanthology.org/2023.eacl-main.156/}.',
'tlc':r'S. Petryk, S. Whitehead, J. E. Gonzalez, T. Darrell, A. Rohrbach và M. Rohrbach. Simple Token-Level Confidence Improves Caption Correctness. \emph{WACV}, 2024. \url{https://openaccess.thecvf.com/content/WACV2024/html/Petryk_Simple_Token-Level_Confidence_Improves_Caption_Correctness_WACV_2024_paper.html}.',
'mocha':r'A. Ben-Kish, M. Yanuka, M. Alper, R. Giryes và H. Averbuch-Elor. Mitigating Open-Vocabulary Caption Hallucinations. \emph{EMNLP}, 2024, tr. 22680--22698. \url{https://aclanthology.org/2024.emnlp-main.1263/}.',
'yolo':r'Ultralytics. YOLOv8: mô hình và dữ liệu huấn luyện. Tài liệu chính thức, truy cập ngày 09/12/2026. \url{https://docs.ultralytics.com/models/yolov8/}.',
'mcnemar':r'Q. McNemar. Note on the sampling error of the difference between correlated proportions or percentages. \emph{Psychometrika}, 12:153--157, 1947. \url{https://doi.org/10.1007/BF02295996}.'})
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf-8') if m.group(1)!='references.tex' else '',main)
keys=[]
for group in re.findall(r'\\cite\{([^}]+)\}',expanded):
    for key in group.split(','):
        if key not in keys:keys.append(key)
assert all(k in refs for k in keys)
write('references.tex',r'\renewcommand{\refname}{VI. TÀI LIỆU THAM KHẢO}'+'\n'+r'\begin{thebibliography}{99}\fontsize{9}{10}\selectfont\raggedright\setlength{\itemsep}{1pt}'+'\n'+ '\n'.join(r'\bibitem{'+k+'} '+refs[k] for k in keys)+'\n'+r'\end{thebibliography}'+'\n')
write('README.txt','Bản thảo theo dàn ý ngày 09/12/2026. Biên dịch main.tex bằng XeLaTeX hoặc Tectonic (hai lượt). Giữ nguyên thư mục figures và các tệp table_*.tex. Ô trống là số liệu chưa có hoặc chưa xác minh; xem MISSING_RESULTS.md. Tác giả/đơn vị/email để trống theo yêu cầu trước. Không có kết quả mới được tạo trong lượt biên tập này.\n')
write('MISSING_RESULTS.md','''# Các ô còn thiếu\n\n- Bảng 1: tham số học RORPCap/OSIC/VRST; CHAIRs các hàng công bố; SPICE OSIC. Không suy đoán từ tổng tham số hoặc từ mô hình khác.\n- Bảng 2: Baseline beam SCST hai epoch seed43 và McNemar Baseline43–Full43. Không dùng kết quả seed42 thay thế.\n- Bảng 4: độ bao phủ và kiểm định zero-text chưa có trong các phân tích đã xác minh.\n- Bảng 6: TEST Baseline/M2 đủ ba seed; CE43 VALID hoặc M2 partial không được điền vào đây.\n- Bảng 7: FLOPs, thời gian CE M2/Full với cùng điều kiện, SCST Baseline43/M2, suy luận Baseline43/M2 và độ trễ end-to-end.\n\nKhoảng trống phải được giữ cho tới khi có nguồn kết quả; không có nghĩa bằng 0 hoặc không có chi phí. Baseline CE43 nguồn v3 là user-confirmed, chưa API/binary verify; hai review SCST hiện tại dừng trước train.\n''')
print('Composed',P,'references',len(keys),'tables',len(list(P.glob('table_*.tex'))))
