from pathlib import Path
import json,shutil,hashlib
R=Path.cwd();P=R/'experiments/m2_ce_rerank';Q=R/'.git/m2ce245/TEST/rerank';O=R/'docs/m2_ce42_qualitative';O.mkdir(exist_ok=True);(O/'figures').mkdir(exist_ok=True)
read=lambda f:json.loads(f.read_bytes())
a=read(R/'experiments/matched_visual_baseline/test_review_cache/chair_output.json')['sentences']
ds=[{x['image_id']:x for x in rows} for rows in [a,*[read(Q/(k+'_chair_output.json'))['sentences'] for k in ['decoder_rank0','clip_object_fixed']]]]
inputs={x['coco_id']:x for x in read(Q/'inference_inputs.json')}
notes={523816:'Ảnh cho thấy một tấm ván trượt đơn. Xếp hạng lại chọn snowboard thay cho skis, phù hợp hơn với vật thể trong ảnh.',39516:'Câu được chọn sau xếp hạng lại bổ sung spoon. Chiếc thìa xuất hiện ở góc dưới bên phải, trong khi câu trước xếp hạng lại chỉ nhắc bánh và đĩa.',1353:'Ảnh cho thấy trẻ em trên một đoàn tàu đồ chơi. M2 nhắc bench và câu sau xếp hạng lại nhắc chair, vì vậy việc lựa chọn ứng viên chưa khắc phục đúng loại vật thể.'}
s=r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=19mm]{geometry}
\usepackage{fontspec,graphicx}
\setmainfont{Times New Roman}
\setlength{\parindent}{0pt}\setlength{\parskip}{5pt}
\begin{document}
\begin{center}\large\bfseries Ví dụ định tính sau CE, seed 42\end{center}
Các câu được lấy từ mô hình cơ sở CE seed 42 và M2 CE phiên bản 245, best epoch 9. Bước xếp hạng lại tái sử dụng năm ứng viên của lượt TEST phiên bản 248. Ảnh được chọn có chủ đích để minh họa cải thiện và lỗi còn lại, không dùng để ước lượng tần suất lỗi.
'''
record=[]
for i,note in notes.items():
 src=R/f'.git/m2review1512/{i}.jpg' if i==523816 else R/f'tmp/method_docx_20261127/qualitative/coco_{i}.jpg'
 assert hashlib.sha256(src.read_bytes()).hexdigest()==inputs[i]['image_sha256']
 shutil.copyfile(src,O/f'figures/{i}.jpg')
 s+='\n\n'+r'\begin{minipage}{0.28\linewidth}\centering\includegraphics[width=\linewidth,height=49mm,keepaspectratio]{figures/'+str(i)+r'.jpg}\end{minipage}\hfill\begin{minipage}{0.69\linewidth}'+'\n'
 s+=r'\textbf{COCO '+str(i)+r'}\par'+'\n'
 for label,d in zip(['Cơ sở','M2','M2 + xếp hạng lại'],ds):s+=r'\textbf{'+label+'} '+d[i]['caption']+r'\par'+'\n'
 s+=r'\smallskip '+note+r'\end{minipage}\par\vspace{8mm}'+'\n'
 record.append(dict(image_id=i,seed=42,checkpoint=read(Q/'result.json')['checkpoint_sha256'],captions=[d[i]['caption'] for d in ds],image_sha256=inputs[i]['image_sha256'],visual_note=note))
s+=r'\end{document}'
(O/'main.tex').write_text(s,encoding='utf8');(O/'SOURCE.json').write_text(json.dumps(record,ensure_ascii=False,indent=2),encoding='utf8');(O/'.gitignore').write_text('*.pdf\n*.png\n*.log\n*.aux\n')
