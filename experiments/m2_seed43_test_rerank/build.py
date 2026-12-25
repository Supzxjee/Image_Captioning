import ast,json,hashlib,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def literal(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
def setval(s,k,v):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k);ls=s.splitlines(True)
 return ''.join(ls[:n.lineno-1])+k+'='+repr(v)+'\n'+''.join(ls[n.end_lineno:])
parent=R/'experiments/bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_V245_TEST5000_API_2GPU.ipynb';nb=json.loads(parent.read_bytes());setup=''.join(nb['cells'][1]['source']);payload=literal(setup,'SOURCE_PAYLOADS')
cache=R/'experiments/multiseed_completion/m2_43_resume1_cache';identity=json.loads((cache/'identity.json').read_text());best=json.loads((cache/'best_receipt.json').read_text())
source='ducanh3/notebook7bc83c4c76/232';checkpoint=best['sha256'];assert best['epoch']==8 and identity['seed']==43
data=payload['bank_only_test_data.py']
for a,b in [('ducanh2403/2-vi-cai-kia-qua-nhieu/245',source),('3fe31a921742e841c0d3863aac9ab9f00b0cd6b46289f3cf36029ac1fa168226',checkpoint),('epoch=9','epoch=8'),('epoch=10','epoch=9'),('best_epoch=9','best_epoch=8'),('159399','141688'),('5100723','4533976'),('seed=42','seed=43'),('image_grouped_42_plus_epoch','image_grouped_43_plus_epoch'),("len(s['history']) != 9","len(s['history']) != 8"),('range(1, 10)','range(1, 9)'),('v245','v232'),('best9','best8'),('epoch9','epoch8')]:data=data.replace(a,b)
payload['bank_only_test_data.py']=data
payload['M2_ONLY_TRAINING_LOCK.json']=json.dumps(dict(source_version=source,best_checkpoint_sha256=checkpoint,best_VALID_CIDEr=best['CIDEr'],source_sha256=identity['source']['sha256']),indent=2)
payload['run_csa_per_caption_test.py']=payload['run_csa_per_caption_test.py'].replace('seed=42,method=', 'seed=43,method=')
rrnb=json.loads((R/'experiments/m2_ce_rerank/M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb').read_bytes());rr=literal(''.join(rrnb['cells'][1]['source']),'SOURCES')
for n,s in rr.items():
 if n not in payload or n=='score_prompt_test_extra.py':payload[n]=s
payload['REPLAY_RECEIPTS.json']=json.dumps(dict(checkpoint_sha256=checkpoint))
setup=setup.split('\nSOURCE_PAYLOADS = ',1)[0].replace('m2_only_bank_alignment_v245_test5000','m2_ce43_v232_test5000_rerank_run1').replace('ducanh2403/2-vi-cai-kia-qua-nhieu/245',source)
setup=setval(setup,'SEED',43);setup=setval(setup,'WALL_HOURS',4)
setup+="\nDETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')\nif not DETECTIONS.is_file():raise FileNotFoundError('Attach objectdetectionecache')\n"
setup+='SOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})+'\n'
body=''.join(nb['cells'][3]['source'])
body=body.replace("        if Path(name).name!=name:raise ValueError('Invalid source file')","        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Invalid source path')")
body=body.replace("        (SOURCE/name).write_bytes(raw);(preserved/name).write_bytes(raw)","        for root in (SOURCE,preserved):\n            target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)")
marker="    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='M2_ONLY_BANK_ALIGNMENT_TEST5000_COMPLETE'"
assert body.count(marker)==1
extension='''    top1=json.loads((OUTPUT/'result.json').read_text())
    if top1['status']!='M2_ONLY_BANK_ALIGNMENT_TEST5000_COMPLETE' or top1['seed']!=43:raise ValueError('Incomplete/wrong-seed top1')
    (OUTPUT/'top1_result.json').write_text(json.dumps(top1,indent=2))
    out=OUTPUT/'rerank';out.mkdir()
    rr=dict(output=str(out),test_output=str(OUTPUT),dataset_json=str(COCO_JSON),detections=str(DETECTIONS),chair=str(CHAIR),model_cache=str(SOURCE/'hf_cache'),phase_seconds=1800)
    rrconfig=SOURCE/'rerank.json';rrconfig.write_text(json.dumps(rr,indent=2));(out/'protocol.json').write_text(rrconfig.read_text())
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2'],600)
    os.environ.update(PYTHONPATH=str(DEPS)+os.pathsep+str(SOURCE),TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1')
    run([sys.executable,'-u',SOURCE/'csa_per_caption_rerank_data.py',rrconfig],900)
    scorer=SOURCE/'run_csa_per_caption_rerank.py'
    for mode,cap in [('prefetch',900),('text_preflight',180)]:run([sys.executable,'-u',scorer,mode,rrconfig],cap)
    run([*launch,scorer,'worker',rrconfig],1830)
    run([sys.executable,'-u',scorer,'score',rrconfig],5400)
    result=json.loads((out/'result.json').read_text())
    if result['checkpoint_sha256']!=CHECKPOINT_SHA or result['images']!=5000:raise ValueError('Wrong rerank endpoint/cohort')
    for k,v in top1['metrics'].items():
        if k!='NLL' and abs(result['metrics']['decoder_rank0'][k]-v)>1e-7:raise ValueError('Top1 replay metric mismatch '+k)
    for m in result['metrics'].values():m['NLL']=top1['metrics']['NLL']
    result.update(status='M2_CE43_V232_TEST5000_RERANK_COMPLETE',seed=43,CE_epoch=8,CE_source=SOURCE_VERSION,new_caption_decoding=True)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False));(OUTPUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    complete=True
'''
body=body.replace(marker,extension)
nb['cells'][0]['source']='''# M2 CE seed43 v232 best8 · TEST5000 + rerank

Kaggle T4x2, Internet ON. Gắn3Dataset ducanh2403/visual-cache; vuthetam/mscoco-2014(JSON+JPEG); ducanh2403/objectdetectionecache. Bật Secretcodex hoặcKAGGLE_API_TOKEN cóquyềnđọc ducanh3/notebook7bc83c4c76/232. CHECKPOINT_ROOT trống tải best.binexactv232/đúngSHAefe20c3b…; hoặc điền file/rootđãmount. Không cần Datasetbank/prompt/UPT.

Đúng CE43 bestepoch8,khôngSCST. Sinh5000ảnhTEST×5beam/max20/FP32 rồi chấm top1 vàrerankDCO=.3/.4/.3 cùngseed42. Top1result giữriêng; kiểmreranktop1khớptrướccomplete. Bank trongcheckpoint. Khôngtrain/tuning/chọnbest trênTEST.

Cap4h trongmã gồmsetup/GPU/CPU. Giữ toàn bộOutput, nhất làbeam/caption/CLIPscores nếuCPUscorerlỗi, đểrecoverkhôngGPUlại. Gửi m2_ce43_v232_test5000_rerank_run1_review.zip. Static/mock đãkiểm, chưa chạycheckpoint/CLIP/GPU/scorer trênhost.
'''.splitlines(True)
nb['cells'][1]['source']=setup.splitlines(True);nb['cells'][3]['source']=body.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
for n,s in payload.items():
 if n.endswith('.py'):compile(s,n,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE43_V232_TEST5000_RERANK_2GPU.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),source_version=source,checkpoint_sha256=checkpoint,payload_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()},model_executed=False),indent=2));print(name,len(raw))
