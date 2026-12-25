import ast,json,hashlib,tempfile,sys,importlib.util,copy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
P=Path(__file__).resolve().parent;R=P.parents[1]
n=json.loads((P/'M2_CE44_V250_TEST5000_RERANK_2GPU_V2.ipynb').read_bytes());setup=''.join(n['cells'][1]['source'])
def value(k):return ast.literal_eval(next(x.value for x in ast.parse(setup).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==k))
payload=value('SOURCE_PAYLOADS');hashes=value('SOURCE_SHA256');assert value('SEED')==44
assert value('SOURCE_VERSION')=='ducanh3/notebook7bc83c4c76/250' and value('WALL_HOURS')==4
for c in n['cells']:
 if c['cell_type']=='code':
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
for name,s in payload.items():
 assert hashlib.sha256(s.encode()).hexdigest()==hashes[name]
 if name.endswith('.py'):compile(s,name,'exec')
with tempfile.TemporaryDirectory() as tmp:
 root=Path(tmp)
 for name,s in payload.items():
  f=root/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(s,encoding='utf-8')
 sys.path.insert(0,str(root))
 spec=importlib.util.spec_from_file_location('bank_only_test_data',root/'bank_only_test_data.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 lock=mod.lock();assert lock['seed']==44 and lock['epoch']==7 and lock['updates']==123977
 # Real byte hashes of tiny fixtures, no checkpoint/model loading.
 base=root/'downloads';base.mkdir();nested=base/'prior';nested.mkdir()
 (base/'best.bin').write_bytes(b'expected fixture');(nested/'best.bin').write_bytes(b'expected fixture')
 foreign=base/'other';foreign.mkdir();(foreign/'best.bin').write_bytes(b'foreign fixture')
 fixture_sha=hashlib.sha256(b'expected fixture').hexdigest()
 with patch.object(mod,'CHECKPOINT_SHA',fixture_sha):
  assert mod.checkpoint(base)==base/'best.bin'
  assert json.loads((root/'checkpoint_search.json').read_text())['matches']==2
  assert mod.checkpoint(nested/'best.bin')==nested/'best.bin'
  try:mod.checkpoint(foreign);raise AssertionError('foreign checkpoint accepted')
  except ValueError:pass
 for key,bad in [('seed',42),('epoch',9),('source_version','wrong/source/1'),('beam_width',3)]:
  v=dict(lock,**{key:bad})
  try:mod.validate_lock(v);raise AssertionError('foreign lock accepted')
  except ValueError:pass
 identity=json.loads((R/'.git/m2_seed44_resume247_review/identity.json').read_text())
 names={k:None for k in ['core.project.w','core.noun_agg.w','core.verb_agg.w','core.object1.w','core.object2.w','core.relation.w','core.embedding.weight','core.decoder.w','core.head.w','core.nouns','core.verbs']}
 for j in range(166-len(names)):names['core.project.mock'+str(j)]=None
 names['core.nouns']=SimpleNamespace(shape=(5269,512));names['core.verbs']=SimpleNamespace(shape=(1594,512));names['core.embedding.weight']=SimpleNamespace(shape=(10000,512))
 state=dict(epoch=8,batch_cursor=0,phase='train',updates=123977,caption_events=3967229,best_epoch=7,history=[dict(epoch=i) for i in range(1,8)],best_CIDEr=1.2201314829610717)
 ck=dict(state=state,identity=identity,model=names);assert mod.validate_checkpoint_state(ck)['seed']==44
 for wrong in [dict(state,updates=159399),dict(state,best_epoch=9)]:
  try:mod.validate_checkpoint_state(dict(ck,state=wrong));raise AssertionError('wrong best cursor accepted')
  except ValueError:pass
 other=copy.deepcopy(ck);other['identity']['seed']=42
 try:mod.validate_checkpoint_state(other);raise AssertionError('wrong seed accepted')
 except ValueError:pass
 prior=json.loads((R/'experiments/m2_ce_rerank/M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb').read_text())
 t=ast.parse(''.join(prior['cells'][1]['source']));rr=ast.literal_eval(next(x.value for x in t.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')=='SOURCES'))
 for key in ['RERANK_TEST_INPUTS.json','captioning/multiscore_reranking.py','run_csa_per_caption_rerank.py','csa_per_caption_rerank_data.py']:assert payload[key]==rr[key]
 for name in ['bank_layers.py','bank_only_model.py','patch_beam.py']:
  assert hashlib.sha256(payload[name].encode()).hexdigest()==identity['source']['sha256'][name]
body=''.join(n['cells'][3]['source'])
for token in ['top1_result.json','Top1 replay metric mismatch','M2_CE44_V250_TEST5000_RERANK_COMPLETE',"for mode,cap in [('prefetch',900),('text_preflight',180)]"]:assert token in body
checks=dict(passed=True,syntax_two_readers=True,source_hashes=True,seed44_best7_cursor_fixture=True,
            foreign_lock_seed_epoch_source_beam_rejected=True,wrong_checkpoint_seed_cursor_rejected=True,
            training_model_bytes_match=True,rerank_policy_matches_seed42=True,duplicate_identical_checkpoint_copies=True,
            foreign_checkpoint_bytes_rejected=True,direct_file_checkpoint=True,Torch_imported=False,models_executed=False)
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
