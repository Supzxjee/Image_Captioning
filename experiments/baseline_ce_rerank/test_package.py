import ast,json,hashlib,lzma,tempfile,sys,importlib.util
from pathlib import Path
P=Path(__file__).resolve().parent
n=json.loads((P/'BASELINE_CE188_SEED42_TEST5000_RERANK_2GPU.ipynb').read_bytes())
def literal(key):
 return next(ast.literal_eval(a.value) for a in ast.parse(''.join(n['cells'][1]['source'])).body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')==key)
files=json.loads(lzma.decompress((P/'baseline188_beams.xz').read_bytes()))
sources=literal('SOURCES')
with tempfile.TemporaryDirectory() as tmp:
 d=Path(tmp);test=d/'TEST';test.mkdir();out=test/'rerank';out.mkdir()
 for name,code in sources.items():
  f=d/name;f.parent.mkdir(parents=True,exist_ok=True);f.write_text(code,encoding='utf8')
 for name,text in files.items():(test/name).write_bytes(text.encode('utf8'))
 sys.path.insert(0,str(d))
 # Import stdlib/NumPy contracts only; no model or scorer modules.
 spec=importlib.util.spec_from_file_location('rrdata',d/'csa_per_caption_rerank_data.py')
 mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
 inputs=[dict(coco_id=i) for i in json.loads(files['test_lock.json'])['expected_test_ids']]
 (out/'inference_inputs.json').write_text(json.dumps(inputs))
 beams=mod.read_beams(out,dict(checkpoint_sha256=literal('ASSET')['checkpoint']))
 assert len(beams)==5000
 lock=json.loads(files['test_lock.json'])
 assert lock['checkpoint_sha256']==literal('PRIOR')['checkpoint_sha256']
 refhash=hashlib.sha256(files['test_references.json'].encode()).hexdigest()
 assert refhash in sources['csa_per_caption_rerank_data.py']
 for rank in (0,1):
  f=test/f'worker{rank}.json';r=json.loads(f.read_bytes());r['checkpoint_sha256']='foreign';f.write_text(json.dumps(r))
  try:mod.read_beams(out,dict(checkpoint_sha256=literal('ASSET')['checkpoint']))
  except ValueError:pass
  else:raise AssertionError('Foreign endpoint not rejected')
  f.write_bytes(files[f'worker{rank}.json'].encode('utf8'))
for c in n['cells']:
 if c['cell_type']=='code':
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
for k,v in sources.items():
 assert hashlib.sha256(v.encode()).hexdigest()==literal('HASHES')[k]
 if k.endswith('.py'):compile(v,k,'exec')
body=''.join(n['cells'][3]['source'])
assert 'beam_search' not in body and "'train'" not in body
assert all(x in sources['run_csa_per_caption_rerank.py'] for x in ['0.4, 0.3','get_image_features'])
(P/'CHECKS.json').write_text(json.dumps(dict(candidates_verified=25000,foreign_endpoints_rejected=2,source_hashes=True,syntax_two_readers=True,model_run=False,scorer_run=False),indent=2))
print('PASS 25000 candidates/receipts, foreign endpoints, hashes, 2 notebook readers; no Torch/model/scorer')
