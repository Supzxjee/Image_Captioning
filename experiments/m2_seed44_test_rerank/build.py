import ast,json,hashlib,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def value(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
def setval(s,k,v):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k);ls=s.splitlines(True)
 return ''.join(ls[:n.lineno-1])+k+'='+repr(v)+'\n'+''.join(ls[n.end_lineno:])
parent=R/'experiments/m2_seed43_test_rerank/M2_CE43_V232_TEST5000_RERANK_2GPU.ipynb';nb=json.loads(parent.read_bytes());setup=''.join(nb['cells'][1]['source']);payload=value(setup,'SOURCE_PAYLOADS')
prior=json.loads((R/'experiments/m2_seed44_resume247/RESULT.json').read_text());sha=prior['checkpoint_sha256'];assert prior['seed']==44 and prior['best_epoch']==7
data=payload['bank_only_test_data.py']
for a,b in [('ducanh3/notebook7bc83c4c76/232','ducanh3/notebook7bc83c4c76/250'),('efe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5',sha),('epoch=8','epoch=7'),('epoch=9','epoch=8'),('141688','123977'),('4533976','3967229'),('seed=43','seed=44'),('image_grouped_43_plus_epoch','image_grouped_44_plus_epoch'),("len(s['history']) != 8","len(s['history']) != 7"),('range(1, 9)','range(1, 8)'),('v232','v250'),('best8','best7'),('epoch8','epoch7')]:data=data.replace(a,b)
start=data.index('def checkpoint(root):');end=data.index('\n\ndef validate_checkpoint_state',start)
data=data[:start]+'''def checkpoint(root):
    root = Path(root)
    files = [root] if root.is_file() else sorted(root.rglob('best.bin'))
    inventory = [dict(path=str(p),sha256=sha(p)) for p in files if p.is_file()]
    matches = [Path(row['path']) for row in inventory if row['sha256']==CHECKPOINT_SHA]
    if root.is_dir():matches.sort(key=lambda p:(len(p.relative_to(root).parts),str(p)))
    record=dict(expected_sha256=CHECKPOINT_SHA,files=inventory,matches=len(matches),selected=str(matches[0]) if matches else None)
    save(HERE/'checkpoint_search.json',record)
    if not matches:
        raise ValueError('No best.bin matches expected v250 SHA '+CHECKPOINT_SHA+'; inspect checkpoint_search.json')
    print('Checkpoint SHA verified; matching copies:',len(matches),'selected:',matches[0],flush=True)
    return matches[0]
'''+data[end:]
payload['bank_only_test_data.py']=data
sealed=json.loads(payload['M2_ONLY_TRAINING_LOCK.json']);sealed.update(source_version=prior['source_version'],best_checkpoint_sha256=sha,best_VALID_CIDEr=prior['metrics_by_epoch']['7']['CIDEr'])
sealed['source_sha256']=json.loads((R/'.git/m2_seed44_resume247_review/identity.json').read_text())['source']['sha256']
payload['M2_ONLY_TRAINING_LOCK.json']=json.dumps(sealed,indent=2);payload['REPLAY_RECEIPTS.json']=json.dumps(dict(checkpoint_sha256=sha))
payload['run_csa_per_caption_test.py']=payload['run_csa_per_caption_test.py'].replace('seed=43,method=','seed=44,method=')
for k,v in [('SEED',44),('SOURCE_VERSION',prior['source_version']),('SOURCE_PAYLOADS',payload),('SOURCE_SHA256',{n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})]:setup=setval(setup,k,v)
setup=setup.replace('m2_ce43_v232_test5000_rerank_run1','m2_ce44_v250_test5000_rerank_v2_run1')
body=''.join(nb['cells'][3]['source']).replace("top1['seed']!=43","top1['seed']!=44").replace('M2_CE43_V232_TEST5000_RERANK_COMPLETE','M2_CE44_V250_TEST5000_RERANK_COMPLETE').replace('seed=43,CE_epoch=8','seed=44,CE_epoch=7')
body=body.replace("finally:\n    (OUTPUT/'run_status.json')", "finally:\n    if (SOURCE/'checkpoint_search.json').is_file():shutil.copy2(SOURCE/'checkpoint_search.json',OUTPUT/'checkpoint_search.json')\n    (OUTPUT/'run_status.json')")
nb['cells'][0]['source']='''# M2 CE seed44 v250 best7 · TEST5000 + rerank

KaggleT4x2/InternetON. Gắn ducanh2403/visual-cache, vuthetam/mscoco-2014(JSON+JPEG), ducanh2403/objectdetectionecache. Bật Secretcodex/KAGGLE_API_TOKEN cóquyềnđọc ducanh3/notebook7bc83c4c76/250; CHECKPOINT_ROOTđểtrống tảiAPIexactbest.bin hoặcđiềnfile/rootđãmountSHAkhớpb1da53a5…

CE44đãtrainđủ10epoch, bestepoch7theoVALID. Khôngtrainlại. TEST5000/FP32/5beam/max20 vàRRDCO.3/.4/.3nhưseed42/43. Giữtop1_result.json,candidatescores,captions đểrecoverCPU nếulỗi. Sourcequyềntruycậpphảihợp lệ; khôngdùngSecretcủatàikhoảnkhôngđọcđượcsource.

V2 chấpnhậnnhiềubảnsao cùngSHA, ưu tiênđườngdẫnítlồngnhất, vẫntừchốifilekhácSHA. checkpoint_search.jsonlưudanhsách/hash/sốbảnkhớp. Gửi m2_ce44_v250_test5000_rerank_v2_run1_review.zip vàsốSaveVersion. Cap4h trongmã, khôngETA. Static/mockđãkiểm,chưaTorch/checkpointGPU/CLIP/scorer trênhost.
'''.splitlines(True)
nb['cells'][1]['source']=setup.splitlines(True);nb['cells'][3]['source']=body.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
for n,s in payload.items():
 if n.endswith('.py'):compile(s,n,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE44_V250_TEST5000_RERANK_2GPU_V2.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),source_version=prior['source_version'],checkpoint_sha256=sha,payload_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()},model_executed=False),indent=2));print(name,len(raw))
