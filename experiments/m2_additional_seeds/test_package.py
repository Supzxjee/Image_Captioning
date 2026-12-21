"""Stdlib-only package/recipe/resume fixtures. No Torch or model execution."""
import ast,json,hashlib,tempfile,copy
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def literals(s):
 out={}
 for n in ast.parse(s).body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
   try:out[n.targets[0].id]=ast.literal_eval(n.value)
   except (ValueError,TypeError):pass
 return out
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
manifest=read(P/'BUILD.json');assert len(manifest)==4
payloads={}
for name,receipt in manifest.items():
 raw=(P/name).read_bytes();assert len(raw)<1000000 and hashlib.sha256(raw).hexdigest()==receipt['sha256']
 nb=json.loads(raw);v=literals(''.join(nb['cells'][1]['source']));p=v['SOURCE_PAYLOADS'];seed=receipt['seed'];mode=receipt['mode']
 assert v['SEED']==seed and v['SOURCE_VERSION']==''
 assert v['RUN_TAG']==('run1' if mode=='RUN1' else 'resume1')
 assert v['WALL_HOURS']==(10.5 if mode=='RUN1' else 8)
 for c in nb['cells']:
  if c['cell_type']=='code':
   assert not c['outputs'] and c['execution_count'] is None
   for sep in ['', '\n']:compile(sep.join(c['source']),name,'exec')
 old=literals(''.join(read(R/receipt['parent'])['cells'][1]['source']))['SOURCE_PAYLOADS']
 for n,s in p.items():
  assert hashlib.sha256(s.encode()).hexdigest()==v['SOURCE_SHA256'][n]
  if n.endswith('.py'):compile(s,n,'exec')
  expected=old[n].replace("cfg.get('seed') not in (42,43,44)","cfg.get('seed') not in (42,43,44,45)") if seed==45 and n=='csa_full_runtime.py' else old[n]
  assert s==expected,(name,n)
 payloads[(seed,mode)]=p
 if mode=='RESUME':
  execution=''.join(nb['cells'][3]['source']);assert "SOURCE_SHA256,False" in execution and "cfg['resume_root']=binding['root']" in execution
 else:assert 'Use the matching RESUME notebook' in ''.join(nb['cells'][3]['source'])
for seed in [44,45]:
 assert payloads[(seed,'RUN1')]==payloads[(seed,'RESUME')]
 p=payloads[(seed,'RUN1')];ns={};exec(compile(p['ce_binding.py'],'ce_binding.py','exec'),ns)
 with tempfile.TemporaryDirectory() as tmp:
  root=Path(tmp);weights=root/'checkpoint.bin';weights.write_bytes(b'fixture, not model')
  hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in p.items()};receipt=dict(sha256=hashes,commit='fixture')
  identity=dict(method='bank_only_parallel3_xe10_v1',seed=seed,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,sharing=False,sampler=f'image_grouped_{seed}_plus_epoch',test_used=False,source=receipt)
  for n,x in [('identity.json',identity),('source_receipt.json',receipt),('progress.json',dict(updates=100)),('checkpoint_receipt.json',dict(updates=100,sha256=hashlib.sha256(weights.read_bytes()).hexdigest()))]:
   (root/n).write_text(json.dumps(x))
  assert ns['bind'](root,identity['method'],seed,hashes,False)['updates']==100
  for method,s,h in [(identity['method'],999,hashes),('other',seed,hashes),(identity['method'],seed,{})]:
   try:ns['bind'](root,method,s,h,False);raise AssertionError('bad resume accepted')
   except ValueError:pass
  weights.write_bytes(b'damaged')
  try:ns['bind'](root,identity['method'],seed,hashes,False);raise AssertionError('corrupt weights accepted')
  except ValueError:pass
 # Evaluate the real guard expression alone. Its imports/model code are not run.
 function=next(n for n in ast.parse(p['csa_full_runtime.py']).body if isinstance(n,ast.FunctionDef) and n.name=='make_model')
 guard=next(n for n in function.body if isinstance(n,ast.If));condition=compile(ast.Expression(guard.test),'guard','eval')
 cfg=dict(method='bank_only_parallel3_xe10_v1',semantic=False,bank_alignment=True,seed=seed)
 assert eval(condition,{},dict(cfg=cfg)) is False
 assert eval(condition,{},dict(cfg={**cfg,'seed':999})) is True
checks=dict(passed=True,notebooks=4,syntax_two_join_modes=True,payload_hashes=True,recipe_unchanged_except_seed_guard=True,
 fresh_resume_source_parity=True,resume_correct_seed_source_cursor=True,wrong_seed_method_source_corruption_rejected=True,
 Torch_imported=False,model_executed=False,Kaggle_executed=False)
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
