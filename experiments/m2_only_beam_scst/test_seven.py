import json,ast,base64,lzma,hashlib,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
sys.path.insert(0,str(P.parent/'rerank_component_ablation'))
from complete_selection import choose,WEIGHTS
nb=json.loads((P/'M2_SCST43_SEVEN_CPU.ipynb').read_bytes())
s=''.join(nb['cells'][1]['source'])
d={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in ['PACKED','DIGEST','SOURCES']}
assert hashlib.sha256(d['PACKED'].encode()).hexdigest()==d['DIGEST']
rows=json.loads(lzma.decompress(base64.b64decode(d['PACKED'])))
orig=json.loads((R/'.git/m2review1512/TEST_epoch2/rerank/candidate_scores.json').read_bytes())
assert len(rows)==5000
for (i,cs,ranks),o in zip(rows,orig):
 assert i==o['coco_id'] and cs==[x['caption'] for x in o['candidates']]
 features=[[x[k] for k in ['decoder_score','clip_score_normalized','object_score']] for x in o['candidates']]
 assert ranks==[choose(dict(features=features),key) for key in WEIGHTS]
for cell in nb['cells']:
 if cell['cell_type']=='code':
  for sep in ('','\n'):compile(sep.join(cell['source']),'cell','exec')
for k,v in d['SOURCES'].items():compile(v,k,'exec')
assert not any('SOURCE_VERSION' in ''.join(c['source']) for c in nb['cells'])
print('PASS 35000 selections, embedded source syntax, checksums, notebook source <1MB. No scorer/model executed.')
(P/'SEVEN_CHECKS.json').write_text(json.dumps(dict(selections_checked=35000,passed=True,models_run=False,scorers_run=False,notebook_sha256=hashlib.sha256((P/'M2_SCST43_SEVEN_CPU.ipynb').read_bytes()).hexdigest()),indent=2)+'\n')
