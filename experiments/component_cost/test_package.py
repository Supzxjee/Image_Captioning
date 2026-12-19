"""Stdlib-only regression checks, never import Torch or execute a model."""
import ast,copy,hashlib,json,math,sys,types
from pathlib import Path
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P))
from cost_contracts import validate,prefix_lengths,summarize,sample_rows
nb=json.loads((P/'M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb').read_bytes())
def lit(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
setup=''.join(nb['cells'][1]['source']);payload=lit(setup,'SOURCE_PAYLOADS')
for name,code in payload.items():
 assert hashlib.sha256(code.encode()).hexdigest()==lit(setup,'SOURCE_SHA256')[name]
 if name.endswith('.py'):compile(code,name,'exec')
for c in nb['cells']:
 if c['cell_type']=='code':
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
assert len((P/'M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb').read_bytes())<1000000
cfg=dict(width=5,maximum=20,vocab=10000,image_size=224,text_length=77,yolo_imgsz=640,precision='FP32',warmup=10,repeats=30,yolo_images=100,yolo_repeats=3)
validate(cfg)
for k,v in [('maximum',10),('width',3),('yolo_imgsz',320),('precision','FP16'),('repeats',1)]:
 wrong=dict(cfg,**{k:v})
 try:validate(wrong);raise AssertionError(k)
 except ValueError:pass
assert summarize([1,2,3,4])['median_ms']==2.5
assert summarize(list(range(1,101)))['p95_ms']==95
for x in [[],[0],[float('nan')],[-1]]:
 try:summarize(x);raise AssertionError(x)
 except ValueError:pass
records=[dict(cocoid=i,split='test') for i in range(5000)]+[dict(cocoid=6000,split='train')]
a=sample_rows(records,100);assert a==sample_rows(records[::-1],100) and len(a)==len({r['cocoid'] for r in a})==100
# Execute the actual maximum-length driver against a shape-only fake model.
tree=ast.parse(payload['profile_cost.py']);fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='fixed_maximum')
class Memory:
 shape=(1,392,512)
 def __getitem__(self,key):return self
 def expand(self,*args):return self
 def reshape(self,*shape):self.last_shape=shape;return self
class Model:
 def __init__(self):self.encodes=0;self.calls=[]
 def encode(self,*args):self.encodes+=1;return Memory()
 def decode(self,memory,prefix):self.calls.append((memory.last_shape,prefix));return prefix
model=Model();ns=dict(model=model,patches='mock',prefixes=prefix_lengths(5,20))
exec(compile(ast.Module(body=[fn],type_ignores=[]),'maximum driver','exec'),ns)
assert ns['fixed_maximum']()==(5,20)
assert model.encodes==1 and model.calls==[((5,392,512),(5,t)) for t in range(1,21)]
# Check preserved architecture and weight contract bytes.
R=P.parents[1];parent=json.loads((R/'experiments/bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_V245_TEST5000_API_2GPU.ipynb').read_bytes());original=lit(''.join(parent['cells'][1]['source']),'SOURCE_PAYLOADS')
for name in ['bank_only_model.py','csa_patch_model.py','bank_layers.py','memory_fusion.py','bank_only_test_data.py']:
 assert payload[name]==original[name]
body=''.join(nb['cells'][3]['source'])
assert 'torch=='+'' not in body and 'pycocoevalcap==' not in body
assert "YOLO_PATH" in body and "yolo_images=100,yolo_repeats=3" in body
assert 'kv_cache' not in payload['profile_cost.py']
result=dict(passed=True,notebook_sha256=hashlib.sha256((P/'M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb').read_bytes()).hexdigest(),payload_checks=True,shape_only_maximum_driver_calls=20,encode_calls=1,configuration_negative_tests=5,latency_summary_edge_tests=True,deterministic_subset=True,architecture_bytes_preserved=True,Torch_imported=False,model_run=False,profiler_run=False)
(P/'CHECKS.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS packaging/SHA/compile, actual maximum20 driver against shape mocks, negative config/timing tests, deterministic100image subset and architecture preservation. No Torch/profiler/model execution.')
