"""Stdlib/metadata fixtures only, no Torch/model/scorer."""
import ast,json,hashlib,tempfile,sys,importlib.util,copy,zlib,base64,zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
P=Path(__file__).resolve().parent;R=P.parents[1]
def val(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
manifest=json.loads((P/'BUILD.json').read_text());assert len(manifest)==3
for name,h in manifest.items():
 raw=(P/name).read_bytes();assert hashlib.sha256(raw).hexdigest()==h['sha256'] and len(raw)<1000000
 n=json.loads(raw);s=''.join(n['cells'][1]['source']);payload=val(s,'SOURCE_PAYLOADS')
 for c in n['cells']:
  if c['cell_type']=='code':
   for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
 for f,source in payload.items():
  assert hashlib.sha256(source.encode()).hexdigest()==val(s,'SOURCE_SHA256')[f]
  if f.endswith('.py'):compile(source,f,'exec')
 if 'FULL10' in name:
  original=json.loads((R/'experiments/multiseed_completion/BASELINE_CE_SEED44_RUN1_2GPU.ipynb').read_text())
  assert payload==val(''.join(original['cells'][1]['source']),'SOURCE_PAYLOADS')
  assert val(s,'SEED')==44 and val(s,'WALL_HOURS')==20
  assert n['cells'][2]==original['cells'][2] and n['cells'][3]==original['cells'][3]
  tail=''.join(n['cells'][-1]['source'])
  evaluation=zlib.decompress(base64.b64decode(val(tail,'EVALUATION_ZLIB_BASE64'))).decode('utf-8')
  assert hashlib.sha256(evaluation.encode()).hexdigest()==val(tail,'EVALUATION_SHA256')
  standalone=json.loads((P/'BASELINE_CE_SEED44_TEST5000_RERANK_2GPU.ipynb').read_bytes())
  setup=''.join(standalone['cells'][1]['source']).replace("CHECKPOINT_ROOT=''","CHECKPOINT_ROOT=os.environ['BASELINE_COMPLETED_CE_ROOT']").replace('WALL_HOURS=4',"WALL_HOURS=float(os.environ['BASELINE_EVAL_HOURS'])")
  expected='\n\n'.join(setup if i==1 else ''.join(c['source']) for i,c in enumerate(standalone['cells']) if c['cell_type']=='code')
  assert evaluation==expected
  compile(evaluation,'integrated_evaluation','exec')
  assert "run_after_training(OUTPUT,complete,PARENT_DEADLINE" in tail
  assert 'Attach objectdetectionecache BEFORE training' in s
  continue
 seed=val(s,'SEED');assert seed in [43,44]
 assert val(s,'WALL_HOURS')==4
 assert val(s,'SOURCE_VERSION')==('ducanh2403/baseline-ce-seed43-fresh-ce10/3' if seed==43 else '')
 assert '# Optional exact best.bin' not in s and '# Whole completed CE output folder' in s
 body=''.join(n['cells'][3]['source']);assert "EXPECTED_CE_HASHES,True" in body and 'top1_result.json' in body and 'Top1 replay metric mismatch' in body
 assert 'seed=SEED,CE_epoch=binding' in body
 assert 'write_binding_receipts(SOURCE,preserved,binding,SOURCE_SHA256)' in body
 # Execute only the wrapper's NLL reporting statements, not model/scorer code.
 nll_start=body.index("    result['captioner_NLL']")
 nll_end=body.index('    result.update(',nll_start)
 import textwrap
 reporting=dict(top1=dict(metrics=dict(NLL=2.5)),result=dict(metrics=dict(decoder_rank0=dict(CIDEr=1.0),clip_object_fixed=dict(CIDEr=1.1,NLL=-1))))
 exec(textwrap.dedent(body[nll_start:nll_end]),reporting)
 assert reporting['result']['captioner_NLL']==2.5 and reporting['result']['metrics']['decoder_rank0']['NLL']==2.5
 assert 'NLL' not in reporting['result']['metrics']['clip_object_fixed']
 rr=json.loads((R/'experiments/m2_ce_rerank/M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb').read_text());r=val(''.join(rr['cells'][1]['source']),'SOURCES')
 for key in ['RERANK_TEST_INPUTS.json','captioning/multiscore_reranking.py','csa_per_caption_rerank_data.py','run_csa_per_caption_rerank.py']:assert payload[key]==r[key]
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp)
  for f,code in payload.items():
   p=root/f;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(code.encode('utf-8'))
  ns={};exec(compile(payload['ce_binding.py'],'ce_binding','exec'),ns)
  if seed==43:
   prior=R/'experiments/multiseed_completion/baseline43_review_cache'
   ck_receipts={x:json.loads((prior/x).read_text()) for x in ['best_receipt.json','checkpoint_receipt.json']}
   with patch.dict(ns,{'sha':lambda p:ck_receipts[Path(p).name.replace('.bin','_receipt.json')]['sha256']}):binding=ns['bind'](prior,'matched_visual_parallel3_xe10_v1',43,val(s,'EXPECTED_CE_HASHES'),True)
   assert binding['epoch']==8 and binding['sha256']=='1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc'
  else:
   # Completed metadata fixture derived from CE43; synthetic VALID maximum
   # at epoch3, tied at7 verifies earliest-tie selection without model files.
   prior=root/'completed_fixture';prior.mkdir()
   cache=R/'experiments/multiseed_completion/baseline43_review_cache'
   data={x:json.loads((cache/x).read_text()) for x in ['identity.json','progress.json','source_receipt.json','best_receipt.json','checkpoint_receipt.json']}
   receipt=data['source_receipt.json'];receipt['sha256']=val(s,'EXPECTED_CE_HASHES')
   identity=data['identity.json'];identity.update(seed=44,sampler='image_grouped_44_plus_epoch',source=receipt)
   state=data['progress.json'];state.update(best_epoch=3,best_CIDEr=1.3)
   for row in state['history']:row['CIDEr']=1.3 if row['epoch'] in [3,7] else 1.0
   data['best_receipt.json'].update(epoch=3,CIDEr=1.3)
   for f,obj in data.items():(prior/f).write_text(json.dumps(obj))
   receipts={x:data[x.replace('.bin','_receipt.json')]['sha256'] for x in ['best.bin','checkpoint.bin']}
   with patch.dict(ns,{'sha':lambda p:receipts[Path(p).name]}):
    binding=ns['bind'](prior,'matched_visual_parallel3_xe10_v1',44,val(s,'EXPECTED_CE_HASHES'),True)
    assert binding['epoch']==3
    state['updates']-=1;(prior/'progress.json').write_text(json.dumps(state))
    try:ns['bind'](prior,'matched_visual_parallel3_xe10_v1',44,val(s,'EXPECTED_CE_HASHES'),True);raise AssertionError('Incomplete CE accepted')
    except ValueError:pass
    state['updates']+=1;(prior/'progress.json').write_text(json.dumps(state))
    data['best_receipt.json']['epoch']=7;(prior/'best_receipt.json').write_text(json.dumps(data['best_receipt.json']))
    try:ns['bind'](prior,'matched_visual_parallel3_xe10_v1',44,val(s,'EXPECTED_CE_HASHES'),True);raise AssertionError('Late tie accepted')
    except ValueError:pass
  binding['version']='fixture/source/1';(root/'CE_BINDING.json').write_text(json.dumps(binding))
  preserved=root/'output/source';preserved.mkdir(parents=True)
  for f,code in payload.items():
   target=preserved/f;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(code.encode())
  runtime_ns={};exec(compile(payload['runtime_receipts.py'],'runtime_receipts','exec'),runtime_ns)
  embedded=val(s,'SOURCE_SHA256')
  recorded=runtime_ns['write_binding_receipts'](root,preserved,binding,embedded)
  assert recorded==json.loads((preserved.parent/'runtime_source_receipt.json').read_text())
  for f,h in recorded['runtime_sha256'].items():
   assert h==hashlib.sha256((root/f).read_bytes()).hexdigest()==hashlib.sha256((preserved/f).read_bytes()).hexdigest()
  assert recorded['embedded_sha256']==embedded and recorded['CE_epoch']==binding['epoch']
  assert recorded['runtime_sha256']['REPLAY_RECEIPTS.json']!=embedded['REPLAY_RECEIPTS.json']
  for location in [root,preserved]:(location/'baseline_test_data.py').write_text('# corrupt fixture')
  try:runtime_ns['write_binding_receipts'](root,preserved,binding,embedded);raise AssertionError('Changed sealed code accepted')
  except ValueError:pass
  for location in [root,preserved]:(location/'baseline_test_data.py').write_bytes(payload['baseline_test_data.py'].encode())
  (preserved/'baseline_test_data.py').write_text('# corrupt preserved fixture')
  try:runtime_ns['write_binding_receipts'](root,preserved,binding,embedded);raise AssertionError('Mismatched preserved code accepted')
  except ValueError:pass
  (preserved/'baseline_test_data.py').write_bytes(payload['baseline_test_data.py'].encode())
  sys.path.insert(0,str(root));spec=importlib.util.spec_from_file_location('baseline_dynamic'+str(seed),root/'baseline_test_data.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
  # Both fixtures share Python's module cache. Point metadata-only shared lock
  # reader at this fixture before the previous temporary directory disappears.
  mod.shared.HERE=root
  locked=mod.lock();assert locked['seed']==seed and locked['epoch']==binding['epoch']
  names={'core.embedding.weight':SimpleNamespace(shape=(10000,512))}
  for i in range(76):names['core.decoder.mock'+str(i)]=None
  epoch=binding['epoch'];state=dict(epoch=epoch+1,batch_cursor=0,phase='train',updates=epoch*17711,caption_events=epoch*566747,best_epoch=epoch,history=[dict(epoch=i) for i in range(1,epoch+1)],best_CIDEr=binding['CIDEr'])
  ck=dict(state=state,identity=binding['identity'],model=names);assert mod.validate_checkpoint_state(ck)['seed']==seed
  bad=copy.deepcopy(ck);bad['state']['updates']+=1
  try:mod.validate_checkpoint_state(bad);raise AssertionError('bad cursor accepted')
  except ValueError:pass
  bad=dict(locked,seed=42)
  try:mod.validate_lock(bad);raise AssertionError('foreign seed accepted')
  except ValueError:pass
# Exercise only orchestration, replacing the evaluator with a metadata mock.
driver={};exec(compile((P/'integrated_driver.py').read_text(encoding='utf-8'),'integrated_driver','exec'),driver)
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp);train=root/'train';train.mkdir();test=root/'test'
 state=dict(updates=177110,epoch=11,phase='train',caption_events=5667470)
 identity=dict(seed=44,method='matched_visual_parallel3_xe10_v1')
 for f,obj in {'progress.json':state,'identity.json':identity,'result.json':dict(status='MATCHED_VISUAL_PARALLEL3_XE10_COMPLETE'),'best_receipt.json':dict(epoch=3,sha256='bestfixture')}.items():(train/f).write_text(json.dumps(obj))
 (train/'best.bin').write_bytes(b'fixture, never loaded')
 code='# metadata mock only\n';digest=hashlib.sha256(code.encode()).hexdigest();calls=[]
 def mock_run(args,timeout,env):
  assert Path(args[-1]).read_bytes()==code.encode()
  assert env['BASELINE_COMPLETED_CE_ROOT']==str(train) and 0<float(env['BASELINE_EVAL_HOURS'])<=4
  calls.append((timeout,env));test.mkdir(exist_ok=True)
  (test/'result.json').write_text(json.dumps(dict(status='BASELINE_CE_TEST5000_RERANK_COMPLETE',seed=44,CE_epoch=3,checkpoint_sha256='bestfixture')))
 with patch.dict(driver,{'time':SimpleNamespace(monotonic=lambda:100)}):
  result=driver['run_after_training'](train,True,1000,code,digest,mock_run,test)
  assert result['test_rerank_complete'] and result['evaluation_seconds_cap']==840
  with zipfile.ZipFile(root/'baseline_ce_seed44_full10_test_rerank_review.zip') as z:
   assert 'train/progress.json' in z.namelist() and 'test/result.json' in z.namelist()
   assert not any(p.endswith('.bin') for p in z.namelist())
  def rejected(done,deadline,sha=digest):
   before=len(calls)
   try:driver['run_after_training'](train,done,deadline,code,sha,mock_run,test);raise AssertionError('Invalid integrated run accepted')
   except (ValueError,TimeoutError):pass
   assert len(calls)==before
  rejected(False,1000);rejected(True,200);rejected(True,1000,'wrongsha')
  state['updates']-=1;(train/'progress.json').write_text(json.dumps(state));rejected(True,1000)
  state['updates']+=1;(train/'progress.json').write_text(json.dumps(state))
  def failed_run(*args):raise RuntimeError('Mock scorer failure')
  try:driver['run_after_training'](train,True,1000,code,digest,failed_run,test);raise AssertionError('Eval failure swallowed')
  except RuntimeError:pass
  assert (train/'best.bin').read_bytes()==b'fixture, never loaded'
  assert not json.loads((train/'post_training/pipeline_status.json').read_text())['test_rerank_complete']
checks=dict(passed=True,notebooks=3,syntax_two_readers=True,payload_hashes=True,train44_payload_unchanged=True,
 baseline43_real_completed_metadata_binding=True,dynamic_best_epoch44_fixture=True,wrong_seed_cursor_rejected=True,
 earliest_VALID_tie_and_incomplete_CE_rejected=True,whole_checkpoint_root_comment=True,exact_source43_v3_blank44=True,
 runtime_receipts_and_tamper_rejections=True,NLL_captioner_separated=True,
 rerank_policy_matches_M2=True,integrated_eval_matches_standalone=True,integrated_mock_success_and_failure=True,
 integrated_shared_deadline_and_incomplete_train_guards=True,Torch_imported=('torch' in sys.modules),models_executed=False)
assert not checks['Torch_imported']
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
