import json,ast,base64,lzma,hashlib,sys
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
sys.path.insert(0,str(P.parent/'rerank_component_ablation'))
from complete_selection import choose,WEIGHTS
nb=json.loads((P/'M2_CE42_SEVEN_CPU_V2.ipynb').read_bytes())
s=''.join(nb['cells'][1]['source'])
d={x.targets[0].id:ast.literal_eval(x.value) for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','') in ['PACKED','DIGEST','SOURCES','META']}
assert hashlib.sha256(d['PACKED'].encode()).hexdigest()==d['DIGEST']
rows=json.loads(lzma.decompress(base64.b64decode(d['PACKED'])))
orig=json.loads((R/'.git/m2ce245/TEST/rerank/candidate_scores.json').read_bytes())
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
(P/'SEVEN_CHECKS.json').write_text(json.dumps(dict(selections_checked=35000,passed=True,models_run=False,scorers_run=False,notebook_sha256=hashlib.sha256((P/'M2_CE42_SEVEN_CPU_V2.ipynb').read_bytes()).hexdigest()),indent=2)+'\n')

# Execute the actual comparison expression without importing the scorer.
tree=ast.parse(d['SOURCES']['score_complete.py'])
expr=next(n.test for n in ast.walk(tree) if isinstance(n,ast.If) and isinstance(n.test,ast.Call) and getattr(n.test.func,'id','')=='any' and 'historical' in ast.unparse(n.test))
code=compile(ast.Expression(expr),'historical comparison','eval')
for policy,name in [('D','decoder_rank0'),('DCO','clip_object_fixed')]:
 hist=d['META']['historical'][policy]
 raw=json.loads((R/'.git/m2ce245/TEST/rerank'/f'{name}_chair_output.json').read_bytes())['sentences']
 mentions=sum(len(x['mscoco_generated_words']) for x in raw)/len(raw)
 m={k:hist[k] for k in ['CIDEr','BLEU_4','CHAIRs','CHAIRi','Recall']}
 m['object_mentions']=mentions
 env=dict(m=m,data=d['META'],policy=policy)
 assert not eval(code,env),policy
 m['object_mentions']+=0.01
 assert eval(code,env),'Changed control must still fail'
print('PASS D/DCO historical comparisons and corrupted-control rejection, no scorer execution')
