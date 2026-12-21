import ast,json,hashlib,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('metrics',P/'metrics.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
x=m.one_image(['cat','cat','tree'],['cat','dog'],['cat','dog'],1)
assert x['hits']==1 and x['available']==1 and x['reference']==2
z=m.one_image(['tree'],['cat','dog'],['dog','cat'],1)
s=m.summarize([x,z]);assert s['bank_coverage']==1/3 and s['micro_recall_available']==1 and s['micro_recall_all']==1/3
assert s['macro_recall_available']==1 and s['images_without_available_reference']==1 and s['reference_overlap_at_k']==.5
assert m.summarize([z])['micro_recall_available'] is None
assert m.summarize([z])['bank_coverage']==0
try:m.one_image(['cat'],['cat'],['cat','cat'],2);raise AssertionError('duplicate accepted')
except ValueError:pass
for k in [1,2]:assert m.one_image(['dog'],['cat','dog'],['dog','cat'],k)['hits']==1
nb=json.loads((P/'CONCEPT_RETRIEVAL_VALID5000_CLIP_B16.ipynb').read_text());setup=''.join(nb['cells'][1]['source']);body=''.join(nb['cells'][3]['source'])
tree=ast.parse(setup)
get=lambda k:ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==k))
payload=get('SOURCE_PAYLOADS');hashes=get('SOURCE_SHA256')
for n,s in payload.items():
 assert hashlib.sha256(s.encode()).hexdigest()==hashes[n]
 if n.endswith('.py'):compile(s,n,'exec')
for c in nb['cells']:
 if c['cell_type']=='code':
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
assert "x['split']=='val'" in payload['extract_references.py']
assert 'get_image_features' in payload['retrieve.py'] and 'stable=True' in payload['retrieve.py']
assert "reference_sum_error" not in payload['retrieve.py']
assert "CUDA_VISIBLE_DEVICES']=''" in body and "pos_env" in body
assert 'cuda_runtime_guard.py' not in body
assert len((P/'CONCEPT_RETRIEVAL_VALID5000_CLIP_B16.ipynb').read_bytes())<1000000
checks=dict(passed=True,syntax_two_join_modes=True,payload_hashes=True,metrics_duplicate_oov_empty_macro_micro=True,
           pinned_pos=True,VALID_only=True,Torch_imported=False,models_executed=False,checkpoint_downloaded=False)
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
