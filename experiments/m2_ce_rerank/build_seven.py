from pathlib import Path
import hashlib,json,base64,lzma,sys
p=Path(__file__).resolve().parent
root=p.parents[1]
q=root/'.git/m2ce245/TEST/rerank'
a=p.parent/'rerank_component_ablation'
sys.path.insert(0,str(a))
from complete_selection import choose,WEIGHTS
def read(f):return json.loads(f.read_bytes())
def sha(b):return hashlib.sha256(b).hexdigest()
nb=read(a/'RERANK_SEVEN_POLICIES_CE179_SCST202_CPU.ipynb')
t=read(q/'result.json')
assert t['checkpoint_sha256']==read(p/'RESULT.json')['checkpoint_sha256']
assert t['seed']==42 and t['CE_epoch']==9 and t['CE_source']=='ducanh2403/2-vi-cai-kia-qua-nhieu/245'
rows=read(q/'candidate_scores.json')
assert len(rows)==len({r['coco_id'] for r in rows})==5000
env=read(q.parent/'environment.json')['evaluator_files']
meta=dict(checkpoint=t['checkpoint_sha256'],historical={'D':t['metrics']['decoder_rank0'],'DCO':t['metrics']['clip_object_fixed']},evaluator_files={k:v for k,v in env.items() if k.startswith(('bleu/','cider/','tokenizer/'))})
for h in meta['historical'].values():
 h['object_mentions']=h['counts']['object_mentions']/h['counts']['images']
out=[]
for r in rows:
 cs=r['candidates']
 f={'features':[[x[k] for k in ('decoder_score','clip_score_normalized','object_score')] for x in cs]}
 ranks=[choose(f,key) for key in WEIGHTS]
 assert ranks[0]==0 and ranks[-1]==r['selected_rank']
 out.append([r['coco_id'],[x['caption'] for x in cs],ranks])
for i in [1353,523816,7288,224974]:
 print(next(x for x in out if x[0]==i))
for j,key in enumerate(WEIGHTS):print(key,sum(cs[rs[j]]!=cs[0] for i,cs,rs in out))
packed=base64.b64encode(lzma.compress(json.dumps(out,separators=(',',':')).encode())).decode()
names=list(WEIGHTS)
src={'complete_selection.py':"WEIGHTS="+repr(WEIGHTS)+"\ndef choose(row,policy):return row['ranks'][list(WEIGHTS).index(policy)]\n",
'score_complete.py':(a/'score_complete.py').read_text().replace("VALID_grid='Historical v190 exported separately, not fitted on these checkpoints'","checkpoint=data['checkpoint'],selection='frozen ranks computed from saved D/C/O'")}
src['score_complete.py']=src['score_complete.py'].replace("CHAIRi=h/g)","CHAIRi=h/g,object_mentions=g/5000,Recall=sum(len(set(x['mscoco_gt_words']) & set(x['mscoco_generated_words'])) for x in sent)/sum(len(set(x['mscoco_gt_words'])) for x in sent))")
setup=''.join(nb['cells'][1]['source']).split('SOURCES=')[0].replace('rerank_seven_policies_ce_scst_cpu','m2_ce42_seven_cpu')
setup=setup[:setup.index("print('CPU-")]+"\n"
for k,v in dict(SOURCES=src,SOURCE_SHA256={k:sha(v.encode()) for k,v in src.items()},META=meta,PACKED=packed,DIGEST=sha(packed.encode())).items():setup+=k+'='+repr(v)+'\n'
setup+="COCO=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')\n"
helper="""def fetch_snapshot():
    import base64,lzma
    if hashlib.sha256(PACKED.encode()).hexdigest()!=DIGEST:raise ValueError('Candidate checksum')
    rows=[dict(coco_id=i,captions=cs,ranks=rs) for i,cs,rs in json.loads(lzma.decompress(base64.b64decode(PACKED)))]
    raw=COCO.read_bytes()
    if hashlib.sha256(raw).hexdigest()!='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d':raise ValueError('Wrong COCO dataset')
    refs=sorted([dict(coco_id=int(r['cocoid']),references=[s['raw'] for s in r['sentences']]) for r in json.loads(raw)['images'] if r['split']=='test'],key=lambda x:x['coco_id'])
    assert len(rows)==len(refs)==5000 and [x['coco_id'] for x in rows]==[x['coco_id'] for x in refs]
    return json.dumps(dict(stages=dict(M2_CE42=dict(META,rows=rows,references=refs)))).encode()

def run("""+''.join(nb['cells'][2]['source']).split('def run(')[1]
body=''.join(nb['cells'][3]['source']).replace('snapshot_url=SNAPSHOT_URL,compressed_sha256=COMPRESSED_SHA256,raw_sha256=SNAPSHOT_SHA256','packed_sha256=DIGEST,checkpoint=META["checkpoint"]')
intro='# M2 seed 42 · CE245 best9 · 7 tổ hợp điểm\nCPU, Internet ON. Gắn vuthetam/mscoco-2014. Các chỉ số ứng viên được tính sẵn từ 25.000 câu, theo thứ tự D, C, O, DC, DO, CO, DCO. Trọng số giữ tỷ lệ 3/4/3 và chuẩn hóa lại. Kiểm tra D và DCO với kết quả gốc. Gửi m2_ce42_seven_cpu_review.zip.'
for i,s in enumerate([intro,setup,helper,body]):
 nb['cells'][i]['source']=s.splitlines(True)
 if i:
  for sep in ('','\n'):compile(sep.join(nb['cells'][i]['source']),'cell','exec')
for k,v in src.items():compile(v,k,'exec')
raw=json.dumps(nb,ensure_ascii=False).encode()
assert len(raw)<1000000
file=p/'M2_CE42_SEVEN_CPU_V2.ipynb'
file.write_bytes(raw)
(Path.home()/'Downloads'/file.name).write_bytes(raw)
print(len(raw),sha(raw))

