import ast,json,hashlib,subprocess,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def literal(s,key):return ast.literal_eval(next(x.value for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==key))
def set_literal(s,key,value):
 n=next(x for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==key);lines=s.splitlines(True)
 return ''.join(lines[:n.lineno-1])+key+'='+repr(value)+'\n'+''.join(lines[n.end_lineno:])
parent=R/'experiments/m2_ce_rerank/M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb'
nb=json.loads(parent.read_bytes());s=''.join(nb['cells'][1]['source']);sources=literal(s,'SOURCES')
asset=json.loads((P/'ASSET.json').read_text());prior=json.loads((R/'experiments/matched_visual_baseline/TEST_RESULT.json').read_text())
assert asset['checkpoint']==prior['checkpoint_sha256']
sources['REPLAY_RECEIPTS.json']=json.dumps(dict(checkpoint_sha256=asset['checkpoint']))
commit=subprocess.check_output(['git','rev-parse','0afccce'],cwd=R,text=True).strip()
url=f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/baseline_ce_rerank/baseline188_beams.xz'
for key,value in [('SOURCES',sources),('HASHES',{n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()}),('ASSET',asset),('PRIOR',prior),('URL',url)]:s=set_literal(s,key,value)
s=s.replace('m2_ce245_seed42_rerank_test5000_run1','baseline_ce188_seed42_rerank_test5000_run1')
nb['cells'][1]['source']=s.splitlines(True)
body=''.join(nb['cells'][3]['source']).replace('M2_CE245_SEED42_TEST_RERANK_COMPLETE','BASELINE_CE188_SEED42_TEST_RERANK_COMPLETE').replace("original_TEST_source='ducanh2403/2-vi-cai-kia-qua-nhieu/248'","original_TEST_source='ducanh3/notebook7bc83c4c76/189'")
nb['cells'][3]['source']=body.splitlines(True)
nb['cells'][0]['source']='''# Baseline CE seed42 v188 · TEST5000 + fixed rerank

Tái dùng25000ứng viên từTESTv189, checkpoint Baseline matchedparallel3 CE42v188best9. Cùng D/C/O=.3/.4/.3, CLIPB16 và detectorcache nhưM2CE42. Không train/sinh lại caption/tảicheckpoint. Báo cả Baseline top1 và Baseline+rerank, kiểmđối chiếu top1 lịch sử119.96CIDEr/5.22%CHAIRs. Chọn câu không dùng tham chiếu.

Kaggle GPU T4x2, Internet ON. Gắn vuthetam/mscoco-2014 (metadata+JPEG) và ducanh2403/objectdetectionecache. Không cần Secret, visual-cache hay semantic-bank. Gói ứng viên tải từcommit khóaSHA.

Output baseline_ce188_seed42_rerank_test5000_run1. Giữ toàn bộOutput nếu scorerCPU lỗi để không chấmCLIP lại. Gửi baseline_ce188_seed42_rerank_test5000_run1_review.zip. Cap4h trongmã, khôngETA. Đãstatic/metadata/mock, chưaTorch/CLIP/scorer/GPU trênhost.
'''.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['outputs']=[];c['execution_count']=None
  for sep in ['','\n']:compile(sep.join(c['source']),'cell','exec')
for n,v in sources.items():
 if n.endswith('.py'):compile(v,n,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='BASELINE_CE188_SEED42_TEST5000_RERANK_2GPU.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),asset_commit=commit,asset_url=url,source_sha256={n:hashlib.sha256(v.encode()).hexdigest() for n,v in sources.items()},model_executed=False),indent=2))
print(name,len(raw))
