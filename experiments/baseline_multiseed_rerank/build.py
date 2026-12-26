import ast,json,hashlib,copy,shutil,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];D=Path.home()/'Downloads'
def val(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
def setval(s,k,v):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k);ls=s.splitlines(True)
 return ''.join(ls[:n.lineno-1])+k+'='+repr(v)+'\n'+''.join(ls[n.end_lineno:])
build={}
def emit(n,name):
 for c in n['cells']:
  if c['cell_type']=='code':
   c['execution_count']=None;c['outputs']=[]
   for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
 raw=json.dumps(n,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
 (P/name).write_bytes(raw);shutil.copy2(P/name,D/name);build[name]=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
# Seed44 fresh training, changing only the wrapper duration/output label.
train_parent=R/'experiments/multiseed_completion/BASELINE_CE_SEED44_RUN1_2GPU.ipynb';train=json.loads(train_parent.read_bytes());s=''.join(train['cells'][1]['source'])
training44=val(s,'SOURCE_SHA256')
s=setval(s,'WALL_HOURS',20);s=setval(s,'RUN_TAG','full10');train['cells'][1]['source']=s.splitlines(True)
train['cells'][0]['source']='''# Baseline CE seed 44 — train fresh đủ 10 epoch

Chọn T4 × 2, bật Internet. Gắn `ducanh2403/visual-cache` và `vuthetam/mscoco-2014`. Không cần Secret, bank, prompt hoặc detector.

Giữ recipe seed 42/43: parallel decoder 3 lớp, dropout 0.2, FP32, global batch 32, per-caption, CE10. Chọn best theo max VALID CIDEr. `WALL_HOURS=20` chỉ là giới hạn mã; thời lượng phiên do Kaggle cấp.

Giữ toàn bộ Output. Gửi `baseline_matched_parallel3_seed44_full10_review.zip` kèm nguồn Save Version. Lượt này chưa chấm TEST. Agent chỉ kiểm tra static/metadata/mock, chưa chạy mô hình/GPU/scorer.
'''.splitlines(True)
emit(train,'BASELINE_CE_SEED44_FULL10_2GPU.ipynb')
parent=R/'experiments/matched_visual_baseline/BASELINE_MATCHED_PARALLEL3_V188_TEST5000_API_2GPU.ipynb';template=json.loads(parent.read_bytes())
rrnb=json.loads((R/'experiments/m2_seed43_test_rerank/M2_CE43_V232_TEST5000_RERANK_2GPU.ipynb').read_bytes());rr=val(''.join(rrnb['cells'][1]['source']),'SOURCE_PAYLOADS')
extra=''.join(rrnb['cells'][3]['source']);a=extra.index('    top1=json.loads');b=extra.index('except BaseException:',a);extension=extra[a:b]
for seed in [43,44]:
 nb=copy.deepcopy(template);setup=''.join(nb['cells'][1]['source']);payload=val(setup,'SOURCE_PAYLOADS');body=''.join(nb['cells'][3]['source'])
 ce=json.loads((R/f'experiments/multiseed_completion/BASELINE_CE_SEED{seed}_RUN1_2GPU.ipynb').read_bytes());expected=val(''.join(ce['cells'][1]['source']),'SOURCE_SHA256')
 assert seed!=44 or expected==training44
 payload['baseline_test_data.py']=(P/'baseline_dynamic.py').read_text(encoding='utf-8');payload['ce_binding.py']=(R/'experiments/multiseed_completion/ce_binding.py').read_text(encoding='utf-8')
 payload['runtime_receipts.py']=(P/'runtime_receipts.py').read_text(encoding='utf-8')
 for n,code in rr.items():
  if n not in payload and n not in ['bank_only_test_data.py','bank_only_inference_guard.py','bank_only_model.py','M2_ONLY_TRAINING_LOCK.json','M2_ONLY_TEST_PROTOCOL.md']:payload[n]=code
 payload['score_prompt_test_extra.py']=rr['score_prompt_test_extra.py']
 worker=payload['run_csa_per_caption_test.py'];anchor='images=5000,checkpoint_sha256=contracts(cfg).CHECKPOINT_SHA'
 assert anchor in worker;payload['run_csa_per_caption_test.py']=worker.replace(anchor,"images=5000,seed=contracts(cfg).lock()['seed'],checkpoint_sha256=contracts(cfg).CHECKPOINT_SHA")
 setup=setup.split('\nSOURCE_PAYLOADS = ',1)[0]
 setup=setval(setup,'SEED',seed);setup=setval(setup,'WALL_HOURS',4)
 setup=setval(setup,'SOURCE_VERSION','ducanh2403/baseline-ce-seed43-fresh-ce10/3' if seed==43 else '')
 setup=setup.replace('# Optional exact best.bin. Blank downloads it through API.', '# Whole completed CE output folder with metadata and best/latest weights. Blank uses exact-version API.')
 setup=setup.replace('baseline_matched_parallel3_v188_test5000',f'baseline_ce_seed{seed}_test5000_rerank_run1')
 setup+="\nDETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')\nif not DETECTIONS.is_file():raise FileNotFoundError('Attach objectdetectionecache')\n"
 setup+="if not SOURCE_VERSION and not CHECKPOINT_ROOT:raise ValueError('Set exact completed CE output SOURCE_VERSION or whole CHECKPOINT_ROOT before evaluation')\n"
 setup+='EXPECTED_CE_HASHES='+repr(expected)+'\nSOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})+'\n'
 body=body.replace("        if Path(name).name!=name:raise ValueError('Invalid source file')","        if Path(name).is_absolute() or '..' in Path(name).parts:raise ValueError('Invalid source path')")
 body=body.replace("        (SOURCE/name).write_bytes(raw);(preserved/name).write_bytes(raw)","        for root in (SOURCE,preserved):\n            target=root/name;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)")
 a=body.index('    sys.path.insert');b=body.index("    run([sys.executable,'-u',SOURCE/'run_csa_per_caption_test.py','checkpoint_preflight'",a)
 binding="""    sys.path.insert(0,str(SOURCE))
    from ce_binding import obtain,bind
    prior=obtain(CHECKPOINT_ROOT,SOURCE_VERSION,run,SOURCE,OUTPUT,TOKENS,ROUTING_PREFLIGHT)
    binding=bind(prior,'matched_visual_parallel3_xe10_v1',SEED,EXPECTED_CE_HASHES,True)
    if SEED==43 and binding['sha256']!='1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc':raise ValueError('Need reviewed CE43 best8')
    binding['version']=SOURCE_VERSION or 'mounted_completed_CE_seed'+str(SEED)
    from runtime_receipts import write_binding_receipts
    write_binding_receipts(SOURCE,preserved,binding,SOURCE_SHA256)
    from baseline_test_data import checkpoint,VERSION,CHECKPOINT_SHA
    weights=checkpoint(binding['checkpoint']);cfg['checkpoint_root']=str(weights);write_config()
    (OUTPUT/'checkpoint_source.json').write_text(json.dumps(dict(version=VERSION,seed=SEED,epoch=binding['epoch'],sha256=CHECKPOINT_SHA),indent=2))
"""
 body=body[:a]+binding+body[b:]
 marker="    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='BASELINE_MATCHED_PARALLEL3_TEST5000_COMPLETE'";assert marker in body
 e=extension.replace('M2_ONLY_BANK_ALIGNMENT_TEST5000_COMPLETE','BASELINE_MATCHED_PARALLEL3_TEST5000_COMPLETE').replace("top1['seed']!=43","top1['seed']!=SEED").replace("status='M2_CE43_V232_TEST5000_RERANK_COMPLETE',seed=43,CE_epoch=8,CE_source=SOURCE_VERSION", "status='BASELINE_CE_TEST5000_RERANK_COMPLETE',seed=SEED,CE_epoch=binding['epoch'],CE_source=binding['version']")
 nll="    for m in result['metrics'].values():m['NLL']=top1['metrics']['NLL']"
 assert nll in e
 e=e.replace(nll,"    result['captioner_NLL']=top1['metrics']['NLL']\n    result['metrics']['decoder_rank0']['NLL']=top1['metrics']['NLL']\n    result['metrics']['clip_object_fixed'].pop('NLL',None)\n    result['NLL_note']='captioner_NLL and decoder_rank0.NLL belong to the frozen captioner; selected reranked-caption NLL was not evaluated'")
 body=body.replace(marker,e)
 nb['cells'][0]['source']=f'''# Baseline CE seed {seed} — TEST5000, top1 và rerank

Chọn T4 × 2, bật Internet. Gắn `visual-cache`, `mscoco-2014` (JSON + JPEG), `objectdetectionecache` cùng nguồn M2. Khi tải qua API, bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc đúng nguồn.

{'Nguồn CE43 v3 đã điền sẵn.' if seed==43 else 'Sau khi CE44 hoàn tất, điền SOURCE_VERSION=owner/notebook/version. Nguồn CE44 hiện để trống.'} Nếu dùng `CHECKPOINT_ROOT`, trỏ tới toàn bộ output CE hoàn tất, gồm metadata và best/latest weights.

Binding kiểm CE10, seed, method, source SHA, cursor, first max VALID CIDEr, best/latest SHA trước khi load model. Giữ baseline parallel3, vocab 10.000, beam5, max20, FP32 và TEST5000. Xuất top1 và rerank D/C/O=0.3/0.4/0.3 cùng M2. NLL captioner được ghi riêng; chưa chấm NLL cho câu rerank được chọn.

Cap 4 giờ trong mã. Giữ toàn bộ Output và gửi `baseline_ce_seed{seed}_test5000_rerank_run1_review.zip` kèm Save Version. Agent chỉ kiểm tra static/metadata/mock, chưa chạy Torch/model/GPU/scorer.
'''.splitlines(True)
 nb['cells'][1]['source']=setup.splitlines(True);nb['cells'][3]['source']=body.splitlines(True)
 for n,s in payload.items():
  if n.endswith('.py'):compile(s,n,'exec')
 emit(nb,f'BASELINE_CE_SEED{seed}_TEST5000_RERANK_2GPU.ipynb')
(P/'BUILD.json').write_text(json.dumps(build,indent=2))
with zipfile.ZipFile(D/'BASELINE_CE43_44_TRAIN_TEST_RERANK.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in build:z.write(P/name,name)
 z.write(P/'GUIDE.md','HUONG_DAN.md')
print(build)
