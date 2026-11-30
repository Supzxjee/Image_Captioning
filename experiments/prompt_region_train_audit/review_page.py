"""Offline review page. Labels remain unscored; no inferred human judgments."""
import base64
import json
from pathlib import Path


def create(cases,images,out,cohort_sha):
    records=[]
    for row in cases:
        value=dict(row);image=images[str(row['coco_id'])]
        value['image_data']='data:image/jpeg;base64,'+base64.b64encode((out/image['thumbnail']).read_bytes()).decode() if image['ok'] else None
        records.append(value)
    data=json.dumps(records,ensure_ascii=False).replace('<','\\u003c')
    page='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm tra prompt–vùng TRAIN</title>
<style>body{font:16px Arial,sans-serif;background:#f2f5f8;margin:24px;color:#182635}main{max-width:1080px;margin:auto}article{background:white;padding:20px;margin:24px 0;border:1px solid #ccd6df;border-radius:8px}canvas{width:100%;max-width:900px;height:auto;border:1px solid #ddd}button,select,input,textarea{font:inherit;padding:8px;margin:6px 0}textarea{display:block;width:94%;height:48px}.meta{font-size:14px;color:#465869}header{position:sticky;top:0;background:#f2f5f8;padding:10px 0;z-index:2}.legend{line-height:1.7}.bad{color:#b03925}</style>
<main><header><b>Kiểm tra prompt–vùng TRAIN</b> · <span id="progress"></span><br>
<input id="reviewer" placeholder="Tên người kiểm tra"><button id="download">Tải nhãn JSON</button>
<label><input id="upt" type="checkbox" checked> Hiện box UPT</label> <label><input id="gt" type="checkbox" checked> Hiện GT cùng lớp</label></header>
<p>Đây là kiểm tra có hỗ trợ annotation, không chấm mù. Màu cam: vùng YOLO thực sự được M3 dùng; xanh dương nét đứt: box UPT. Xanh lá: GT cùng lớp (không crowd). Với quan hệ, cam là vùng chủ thể, tím là vùng đối tượng.</p>
<p><b>Không được annotation xác nhận không đồng nghĩa prompt sai.</b> Chọn Không rõ nếu ảnh hoặc vùng không đủ bằng chứng. Chỉ chấm quan hệ khi thấy rõ đúng cặp chủ thể–đối tượng. Các mục bắt đầu ở Chưa chấm.</p><div id="cards"></div></main>
<script>
const rows=DATA,cohort='COHORT',key='native-train-prompt-review/'+cohort;let answers={};
try{answers=JSON.parse(localStorage.getItem(key)||'{}')}catch(e){}
const drawings=[];const root=document.getElementById('cards');
function persist(){try{localStorage.setItem(key,JSON.stringify(answers))}catch(e){};document.getElementById('progress').textContent=`Đã chấm ${rows.filter(r=>answers[r.case_id]?.label).length}/${rows.length}`}
function line(ctx,b,color,dash,label,w,h){ctx.strokeStyle=color;ctx.fillStyle=color;ctx.lineWidth=3;ctx.setLineDash(dash);ctx.strokeRect(b[0]*w,b[1]*h,(b[2]-b[0])*w,(b[3]-b[1])*h);ctx.setLineDash([]);ctx.font='15px Arial';ctx.fillText(label,Math.max(2,b[0]*w+3),Math.max(17,b[1]*h+16))}
for(const [i,r] of rows.entries()){
 const card=document.createElement('article');root.append(card);const title=document.createElement('h3');title.textContent=`${i+1}. COCO ${r.coco_id} · ${r.kind==='object'?'Đối tượng':'Quan hệ'}`;card.append(title);
 const phrase=document.createElement('p');phrase.textContent=r.native_text;phrase.style.fontWeight='bold';card.append(phrase);
 const meta=document.createElement('p');meta.className='meta';meta.textContent=`${r.case_id} · ${r.annotation_status}`;card.append(meta);
 const canvas=document.createElement('canvas');canvas.width=r.width;canvas.height=r.height;card.append(canvas);const ctx=canvas.getContext('2d');const image=new Image();
 const draw=()=>{if(!image.complete||!image.naturalWidth)return;ctx.clearRect(0,0,canvas.width,canvas.height);ctx.drawImage(image,0,0,canvas.width,canvas.height);const parts=r.kind==='object'?[[r,'#d66a00','ROI']]:[[r.subject,'#d66a00','Subject ROI'],[r.object,'#8544ad','Object ROI']];
 for(const [p,c,t] of parts){if(document.getElementById('gt').checked)for(const g of p.ROI_annotation.top_same_class)line(ctx,g.box,'#16883f',[],`GT ${g.category}`,r.width,r.height);if(document.getElementById('upt').checked)line(ctx,p.UPT_box,'#2379c2',[8,5],'UPT',r.width,r.height);line(ctx,p.ROI_box,c,[],t,r.width,r.height)}};
 if(r.image_data){image.onload=draw;image.src=r.image_data;drawings.push(draw)}else{meta.textContent+=' · Không tải được ảnh';meta.className+=' bad'}
 const select=document.createElement('select');const labels=r.kind==='object'?[['','Chưa chấm'],['correct','Đúng đối tượng và vùng'],['wrong_label','Sai tên/lớp đối tượng'],['wrong_region','Đối tượng có trong ảnh nhưng vùng ghép sai'],['wrong_instance','Đúng lớp nhưng nhầm thực thể'],['ambiguous','Không rõ'],['cannot_view','Không xem được ảnh']]:[['','Chưa chấm'],['correct','Đúng cặp và quan hệ'],['wrong_subject','Sai chủ thể'],['wrong_object','Sai đối tượng đích'],['wrong_relation','Sai hành động/quan hệ'],['ambiguous','Không rõ'],['cannot_view','Không xem được ảnh']];
 for(const [v,t] of labels){const option=document.createElement('option');option.value=v;option.textContent=t;select.append(option)}select.value=answers[r.case_id]?.label||'';card.append(select);
 const notes=document.createElement('textarea');notes.placeholder='Ghi chú bằng chứng trên ảnh (nếu cần)';notes.value=answers[r.case_id]?.notes||'';card.append(notes);
 function changed(){answers[r.case_id]={case_id:r.case_id,coco_id:r.coco_id,kind:r.kind,label:select.value,notes:notes.value};persist()};select.onchange=changed;notes.oninput=changed;
}
document.getElementById('upt').onchange=()=>drawings.forEach(f=>f());document.getElementById('gt').onchange=()=>drawings.forEach(f=>f());
document.getElementById('download').onclick=()=>{const value={schema:'native_prompt_region_train_labels_v1',cohort_sha256:cohort,reviewer:document.getElementById('reviewer').value,annotation_assisted:true,labels:rows.map(r=>answers[r.case_id]||{case_id:r.case_id,coco_id:r.coco_id,kind:r.kind,label:'',notes:''})};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));a.download='native_prompt_region_train_labels.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};persist();
</script></html>'''
    page=page.replace('DATA',data,1).replace('COHORT',cohort_sha,1)
    (out/'review.html').write_text(page,encoding='utf-8')
