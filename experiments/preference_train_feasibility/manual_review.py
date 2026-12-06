"""Offline blind A/B review and later label accounting; never creates judgments."""
import argparse
import base64
from concurrent.futures import ThreadPoolExecutor,as_completed
import csv
import io
import json
from pathlib import Path
import re
from urllib.request import urlopen
import zipfile
from audit_common import SEED,digest,manual_sample,manual_outcome,read,save,sha


def image_file(meta, root, out):
    from PIL import Image
    filename=meta['file_name'];match=re.fullmatch(r'COCO_(train|val)2014_([0-9]{12})[.]jpg',filename)
    if not match:raise ValueError('Unexpected official filename')
    split=match[1]+'2014';raw=None;origin=None
    for p in (root/filename,root/split/filename,root/'images'/split/filename,root/split/split/filename):
        if p.is_file():raw=p.read_bytes();origin=str(p);break
    if raw is None:
        for p in (root/(split+'.zip'),root/'images'/(split+'.zip')):
            if not p.is_file():continue
            with zipfile.ZipFile(p) as z:
                names=[n for n in (filename,split+'/'+filename) if n in z.namelist()]
                if len(names)!=1:raise ValueError('Missing/ambiguous image archive member')
                raw=z.read(names[0]);origin=str(p)+'!'+names[0]
            break
    if raw is None:
        origin=f'https://s3.amazonaws.com/images.cocodataset.org/{split}/{filename}'
        with urlopen(origin,timeout=30) as response:raw=response.read(10*1024**2+1)
    if len(raw)>10*1024**2:raise ValueError('Unexpected image size')
    with Image.open(io.BytesIO(raw)) as image:
        if image.size!=(meta['width'],meta['height']):raise ValueError('Image dimensions differ')
        image=image.convert('RGB');image.thumbnail((800,800));target=out/'images'/filename
        image.save(target,'JPEG',quality=82,optimize=True)
    return dict(ok=True,path=str(target.relative_to(out)),source=origin,sha256=sha(target))


def page(rows, path, review_sha, cohort_sha, role):
    data=json.dumps(rows,ensure_ascii=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="vi"><meta charset="utf-8"><title>Kiểm tra cặp chú thích TRAIN</title>
<style>body{font:17px Arial;line-height:1.5;color:#183047;background:#edf2f6;margin:22px}main{max-width:1100px;margin:auto}header{position:sticky;top:0;background:#edf2f6;padding:12px;z-index:2}article{background:white;padding:20px;margin:22px 0;border:1px solid #cad4df;border-radius:10px}.row{display:flex;gap:24px;align-items:flex-start}.picture{width:50%;max-height:480px;object-fit:contain}.captions{flex:1}button,select,input,textarea{font:inherit;padding:8px;margin:5px}textarea{width:90%;height:60px}.error{color:#a22}@media(max-width:700px){.row{display:block}.picture{width:100%}}</style>
<main><header><b>Kiểm tra đối tượng trong hai chú thích</b> · <span id="progress"></span><br>
<input id="reviewer" placeholder="Tên người chấm"><button id="export">Tải nhãn JSON</button></header>
<p>Nhìn ảnh và chọn câu phù hợp hơn về <b>sự hiện diện của đối tượng</b>. Không chọn chỉ vì câu trôi chảy hoặc dài hơn. Nếu hai câu tương đương, chọn Tương đương; nếu ảnh không đủ bằng chứng, chọn Không rõ. Ghi chú khi cả hai sai hoặc tên đối tượng khó xác định. Các câu chưa được chấm sẵn.</p><div id="cards"></div></main>
<script>const rows=__ROWS__, reviewSha=__REVIEW__, cohortSha=__COHORT__, role=__ROLE__;
const storage='preference-train/'+reviewSha+'/'+role;let answers={};try{answers=JSON.parse(localStorage.getItem(storage)||'{}')}catch(e){}
function save(){try{localStorage.setItem(storage,JSON.stringify(answers))}catch(e){};document.getElementById('progress').textContent=rows.filter(r=>answers[r.pair_id]?.choice).length+'/'+rows.length}
for(const [index,r] of rows.entries()){
 const card=document.createElement('article');document.getElementById('cards').append(card);const h=document.createElement('h3');h.textContent=`${index+1}. COCO ${r.image_id}`;card.append(h);
 const row=document.createElement('div');row.className='row';card.append(row);
 if(r.image_data){const im=document.createElement('img');im.className='picture';im.alt='Ảnh COCO '+r.image_id;im.src=r.image_data;row.append(im)}else{const bad=document.createElement('p');bad.textContent='Thiếu ảnh: chọn Không rõ, không suy đoán.';bad.className='error';row.append(bad)}
 const box=document.createElement('div');box.className='captions';row.append(box);
 for(const side of ['A','B']){const p=document.createElement('p');const b=document.createElement('b');b.textContent=side+': ';p.append(b,document.createTextNode(r[side]));box.append(p)}
 const select=document.createElement('select');for(const [value,title] of [['','Chưa chấm'],['A','A trung thực hơn về đối tượng'],['B','B trung thực hơn về đối tượng'],['tie','Hai câu tương đương'],['unclear','Không rõ / thiếu bằng chứng']]){const opt=document.createElement('option');opt.value=value;opt.textContent=title;select.append(opt)}select.value=answers[r.pair_id]?.choice||'';box.append(select);
 const notes=document.createElement('textarea');notes.placeholder='Ghi chú: đối tượng nào có/không có trong ảnh?';notes.value=answers[r.pair_id]?.notes||'';box.append(notes);
 function changed(){answers[r.pair_id]={pair_id:r.pair_id,image_id:r.image_id,choice:select.value,notes:notes.value};save()}select.onchange=changed;notes.oninput=changed;
}
document.getElementById('export').onclick=()=>{const value={schema:'preference_train_labels_v1',review_sha256:reviewSha,cohort_sha256:cohortSha,role,reviewer:document.getElementById('reviewer').value,labels:rows.map(r=>answers[r.pair_id]||{pair_id:r.pair_id,image_id:r.image_id,choice:'',notes:''})};const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(value,null,2)],{type:'application/json'}));a.download='preference_train_'+role+'_labels.json';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),2000)};save();</script></html>'''
    for token,value in [('__ROWS__',data),('__REVIEW__',json.dumps(review_sha)),('__COHORT__',json.dumps(cohort_sha)),('__ROLE__',json.dumps(role))]:
        html=html.replace(token,value,1)
    path.write_text(html,encoding='utf-8')


def build(cfg):
    out=Path(cfg['output']);selected=manual_sample(read(out/'pairs_representative.json'))
    cohort=read(out/'cohort.json');gt=read(out/'ground_truth_selected.json');(out/'images').mkdir()
    images={}
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs={pool.submit(image_file,gt[str(p['image_id'])]['official_image'],Path(cfg['coco_root']),out):p['image_id'] for p in selected}
        for num,job in enumerate(as_completed(jobs),1):
            i=jobs[job]
            try:images[str(i)]=job.result()
            except Exception as error:images[str(i)]=dict(ok=False,error=type(error).__name__+': '+str(error))
            if num%20==0:print('Offline review images',num,'/',len(selected),flush=True)
    rows=[];key={}
    for p in selected:
        i=p['image_id'];pair_id=digest([SEED,i,p['chosen_rank'],p['rejected_rank']])[:24]
        chosen_side='A' if int(digest([SEED,'side',i])[:8],16)%2==0 else 'B';value=images[str(i)]
        row=dict(pair_id=pair_id,image_id=i,A=p['chosen'] if chosen_side=='A' else p['rejected'],
                 B=p['rejected'] if chosen_side=='A' else p['chosen'],image_data=None)
        if value['ok']:row['image_data']='data:image/jpeg;base64,'+base64.b64encode((out/value['path']).read_bytes()).decode()
        rows.append(row);key[pair_id]=dict(chosen_side=chosen_side,**p)
    review_sha=digest([{k:v for k,v in r.items() if k!='image_data'} for r in rows])
    save(out/'manual_key_DO_NOT_SHOW.json',key);save(out/'manual_image_receipt.json',images)
    save(out/'manual_manifest.json',dict(review_sha256=review_sha,cohort_sha256=cohort['sha256'],
         pair_ids=[r['pair_id'] for r in rows],second_rater_pair_ids=[r['pair_id'] for r in rows[:50]],
         sampling='uniform unique eligible images, one representative pair per image',
         expected_manual=200,actual_manual=len(rows),all_images_ready=all(v['ok'] for v in images.values()),
         human_labels_created=False))
    with (out/'manual_blind.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['pair_id','image_id','A','B','choice','notes']);writer.writeheader()
        writer.writerows({**{k:r[k] for k in ('pair_id','image_id','A','B')},'choice':'','notes':''} for r in rows)
    page(rows,out/'review_primary.html',review_sha,cohort['sha256'],'primary')
    page(rows[:50],out/'review_second_rater.html',review_sha,cohort['sha256'],'second')
    print('Blind review ready:',len(rows),'pairs; labels are empty; no train.',flush=True)


def analyze(out, labels_path, second_path=None):
    out=Path(out);manifest=read(out/'manual_manifest.json');key=read(out/'manual_key_DO_NOT_SHOW.json')
    def load(path,role,ids):
        data=read(path)
        if (data['schema']!='preference_train_labels_v1' or data['review_sha256']!=manifest['review_sha256']
                or data['cohort_sha256']!=manifest['cohort_sha256'] or data['role']!=role):raise ValueError('Wrong review labels')
        selected={i:key[i] for i in ids};result=manual_outcome(data['labels'],selected)
        return data,result
    primary,result=load(labels_path,'primary',manifest['pair_ids'])
    if second_path:
        second,second_result=load(second_path,'second',manifest['second_rater_pair_ids'])
        a={r['pair_id']:r['choice'] for r in primary['labels']};b={r['pair_id']:r['choice'] for r in second['labels']}
        n=len(b);observed=sum(a[i]==b[i] for i in b)/n if n else None
        expected=sum(sum(a[i]==c for i in b)*sum(v==c for v in b.values())/n**2 for c in ('A','B','tie','unclear')) if n else None
        result['second_rater']=dict(**second_result,agreement=observed,
            kappa=(observed-expected)/(1-expected) if expected is not None and expected<1 else None,
            independent_annotation_required=True)
    size=read(out/'statistics.json')['numeric_size_gate']
    save(out/'manual_result.json',dict(**result,numeric_size_gate=size,
         gate_requires_shortcut_review=True,automatic_training_approval=False,
         numerical_candidate_for_pilot=size and result['manual_gate'],labels_sha256=sha(labels_path)))
    print('Manual accounting saved; review shortcut diagnostics before any training decision.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest='action',required=True)
    a=sub.add_parser('build');a.add_argument('config')
    a=sub.add_parser('analyze');a.add_argument('output');a.add_argument('labels');a.add_argument('--second')
    args=p.parse_args()
    if args.action=='build':build(read(args.config))
    else:analyze(args.output,args.labels,args.second)
