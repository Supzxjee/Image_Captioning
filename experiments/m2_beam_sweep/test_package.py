from pathlib import Path
import ast,json,os,hashlib,copy
P=Path(__file__).resolve().parent;R=P.parents[1]
nb=json.loads((P/'M2_CE245_SEED42_BEAM_SWEEP_2GPU.ipynb').read_bytes())
def lit(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
setup=''.join(nb['cells'][1]['source']);payload=lit(setup,'SOURCE_PAYLOADS');old=json.loads((R/'experiments/bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_V245_TEST5000_API_2GPU.ipynb').read_bytes());prior=lit(''.join(old['cells'][1]['source']),'SOURCE_PAYLOADS')
for name in ['bank_only_model.py','csa_patch_model.py','bank_layers.py','memory_fusion.py','patch_beam.py','bank_only_test_data.py','bank_only_inference_guard.py']:
 assert payload[name]==prior[name],name
for name,src in payload.items():
 assert hashlib.sha256(src.encode()).hexdigest()==lit(setup,'SOURCE_SHA256')[name]
 if name.endswith('.py'):compile(src,name,'exec')
for c in nb['cells']:
 if c['cell_type']=='code':
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
# Run only contract functions with stdlib fixtures, no Torch/scorer imports.
s=payload['test199_data.py'];tree=ast.parse(s)
func=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ['beam_width','validate_lock','lock']]
gold=json.loads(payload['TEST199_LOCK.json'])
ns=dict(os=os,hashlib=hashlib,VERSION=gold['source_version'],CHECKPOINT_SHA=gold['checkpoint_sha256'],TEST_SIZE=5000,HERE=Path('.'),read=lambda p:copy.deepcopy(gold))
exec(compile(ast.Module(body=func,type_ignores=[]),'contracts','exec'),ns)
saved=os.environ.get('M2_SWEEP_WIDTH')
try:
 for width in [3,5,7,10]:
  os.environ['M2_SWEEP_WIDTH']=str(width);v=ns['lock']();assert v['beam_width']==width and v['expected_test_ids']==gold['expected_test_ids']
  bad=copy.deepcopy(v);bad['beam_width']=4
  try:ns['validate_lock'](bad);raise AssertionError('Wrong width accepted')
  except ValueError:pass
 os.environ['M2_SWEEP_WIDTH']='99'
 try:ns['lock']();raise AssertionError('Unsupported width accepted')
 except ValueError:pass
finally:
 if saved is None:os.environ.pop('M2_SWEEP_WIDTH',None)
 else:os.environ['M2_SWEEP_WIDTH']=saved
body=''.join(nb['cells'][3]['source'])
assert body.count("'prepare','--config',CONFIG")==1
assert 'for width in (5,3,7,10):' in body
assert 'BEAM5_CAPTION_SHA' in body and "phase='beam_'+str(width)" in body
assert 'beam_width=contracts(cfg).lock()' in payload['run_csa_per_caption_test.py']
assert lit(setup,'SOURCE_VERSION')=='ducanh2403/2-vi-cai-kia-qua-nhieu/245'
assert len((P/'M2_CE245_SEED42_BEAM_SWEEP_2GPU.ipynb').read_bytes())<1000000
(P/'CHECKS.json').write_text(json.dumps(dict(contracts_4_widths=True,wrong_width_rejected=True,model_and_beam_code_unchanged=True,one_stage_prepare=True,syntax_and_payload_SHA=True,model_run=False,scorer_run=False),indent=2)+'\n')
print('PASS syntax/SHA, four width contracts and rejection, unchanged model/beam, shared TESTstage, exact CE245 and beam5 controls. No model/scorer run.')
