import ast,json,hashlib,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
parent=R/'experiments/aggregation_inspection/M2_CE42_LEARNED_AGGREGATION_INSPECT_CPU_V2.ipynb'
nb=json.loads(parent.read_bytes());setup=''.join(nb['cells'][1]['source'])
payload=ast.literal_eval(next(n.value for n in ast.parse(setup).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='SOURCE_PAYLOADS'))
payload.pop('inspect_aggregation.py')
for n in ['retrieve.py','extract_references.py','metrics.py']:payload[n]=(P/n).read_text(encoding='utf-8')
payload['lemma_correction.py']=(R/'experiments/csa_paper/lemma_correction.py').read_text(encoding='utf-8')
lock=json.loads((R/'.git/m2ce245/TEST/rerank/clip_assets.json').read_text());payload['CLIP_LOCK.json']=json.dumps({k:lock[k] for k in ['id','revision','files_sha256']},indent=2)
setup=setup.split('SOURCE_PAYLOADS = ',1)[0].replace('m2_ce42_aggregation_inspection_v2_run1','concept_retrieval_valid5000_run1')
setup+="\nif not COCO_JSON.is_file():raise FileNotFoundError('Attach vuthetam/mscoco-2014 with dataset_coco.json and JPEGs')\n"
setup+='SOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})+'\n'
body=''.join(nb['cells'][3]['source']);a=body.index('    inspect_cfg=');b=body.index('except BaseException:',a)
posnb=json.loads((R/'experiments/csa_paper/CSA_LEMMA_TRACE_CPU.ipynb').read_text());pos=''.join(posnb['cells'][-1]['source'])
a1=pos.index("    venv = SOURCE/'pos-env'");b1=pos.index("    run([PYTHON, '-u', SOURCE/'run_lemma_trace.py'",a1)
install=pos[a1:b1].replace('timeout=900','timeout=1200')
body=body[:a]+'''    retrieval_cfg=dict(output=str(OUTPUT),dataset_json=str(COCO_JSON),checkpoint_root=str(weights))
    CONFIG.write_text(json.dumps(retrieval_cfg,indent=2));(OUTPUT/'protocol.json').write_text(CONFIG.read_text())
'''+install+'''    pos_env=os.environ.copy();pos_env['CUDA_VISIBLE_DEVICES']='';pos_env['PYTHONPATH']=str(SOURCE)
    run([PYTHON,'-u',SOURCE/'extract_references.py',CONFIG],1200,pos_env)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2'],600)
    retrieval_env=os.environ.copy();retrieval_env.update(PYTHONPATH=str(DEPS)+os.pathsep+str(SOURCE),USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false')
    run([sys.executable,'-u',SOURCE/'retrieve.py',CONFIG],5400,retrieval_env)
    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='CONCEPT_RETRIEVAL_VALID_COMPLETE'
'''+body[b:]
body=body.replace('    sys.path.insert(0,str(SOURCE))', '''    run([sys.executable,'-c',"import torch; assert torch.cuda.is_available(), 'Select GPU for VALID CLIP encoding'; print('CUDA available; no model loaded')"],60)
    sys.path.insert(0,str(SOURCE))''')
body=body.replace('AGGREGATION INSPECTION COMPLETE; CPU only, no training.','VALID RETRIEVAL COMPLETE; no training or TEST.')
nb['cells'][0]['source']='''# VALID concept recall@K · CLIP B/16

Chỉ khảo sát truy hồi, chưa train. Kaggle GPU T4 (T4×2 dùngGPU0), Internet ON. Gắn **vuthetam/mscoco-2014** có dataset_coco.json và JPEG. Không cần visual/prompt/detector cache. Bật Secret codex hoặc KAGGLE_API_TOKEN để tải đúng bank trong checkpoint ducanh2403/2-vi-cai-kia-qua-nhieu/245 best9; có thể đặt CHECKPOINT_ROOT nếu đã mount đúng file.

Toàn bộ5000Karpathy VALID, khôngTEST. spaCy/M1lemma cố định. CLIP global projected512, normalized, đúng không gian bank; không dùng trung bìnhpatch. Quét noun16/32/64/128 vàverb8/16/32/64. Đo coverage, micro/macro recall cóđiềukiện bank, recall toàn bộlemma và reference-overlap. Có prior topK tần suất TRAIN. Chưa tựchọnK haytuyênbố cải thiệncaption.

Output gồm metrics.csv/result.json, mẫu20ảnhngẫu nhiên sample20.html, global_valid.npy/frozen_banks.npz vàreceipt/SHA đểdùnglại. ReviewZIP khôngchứavectornpy/npz, **giữ toàn bộOutput**. Gửi concept_retrieval_valid5000_run1_review.zip. 2h làstopcap khôngETA. Agent chỉ static/mock; chưa chạy spaCy/CLIP/checkpoint trênhost.
'''.splitlines(True)
nb['cells'][1]['source']=setup.splitlines(True);nb['cells'][3]['source']=body.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['outputs']=[];c['execution_count']=None
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
for n,s in payload.items():
 if n.endswith('.py'):compile(s,n,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='CONCEPT_RETRIEVAL_VALID5000_CLIP_B16.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),syntax=True,model_executed=False,payload_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}),indent=2))
print(name,len(raw))
