"""Host-safe package checks and tiny NumPy arithmetic mocks, no model imports."""
import ast,json,hashlib,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
n=json.loads((P/'M2_CE42_LEARNED_AGGREGATION_INSPECT_CPU.ipynb').read_bytes())
setup=''.join(n['cells'][1]['source']);body=''.join(n['cells'][3]['source'])
tree=ast.parse(setup)
def val(k):return ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==k))
payload=val('SOURCE_PAYLOADS');hashes=val('SOURCE_SHA256')
for k,v in payload.items():
 assert hashlib.sha256(v.encode()).hexdigest()==hashes[k]
 if k.endswith('.py'):compile(v,k,'exec')
for c in n['cells']:
 if c['cell_type']=='code':
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
assert "SOURCE_VERSION='ducanh2403/2-vi-cai-kia-qua-nhieu/245'" in setup
assert 'cuda_runtime_guard' not in body and 'profile_cost' not in body
assert "'.html'" in body and "'inspect_aggregation.py'" in body
bank=json.loads(payload['bank_words_corrected.json'])
assert len(bank['noun'])==5269 and len(bank['verb'])==1594
source=payload['inspect_aggregation.py']
assert 'validate_checkpoint_state(ck)' in source and 'strict=True' in source
assert 'F.normalize(z,dim=-1)' in source and 'p,a=module(bank)' in source
# Synthetic arithmetic only: softmax axis, representative reconstruction, entropy.
b=np.array([[1.,0.],[0.,1.],[1.,1.]])
w=np.array([[1.,0.],[-1.,2.],[0.,1.]])
a=np.exp(w-w.max(axis=0));a/=a.sum(axis=0)
z=b@np.array([[2.,0.],[0.,3.]])
p=a.T@z
assert np.allclose(a.sum(0),1)
assert np.allclose(p[0],sum(a[i,0]*z[i] for i in range(3)))
uniform=np.ones(3)/3;h=-(uniform*np.log(uniform)).sum()
assert abs(h/math.log(3)-1)<1e-12 and abs(math.exp(h)-3)<1e-12
# Cosine invariant to positive rescaling, and uses projected coordinates.
def norm(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
assert np.allclose(norm(p)@norm(z).T,norm(p*7)@norm(z*4).T)
result=dict(passed=True,syntax_two_join_modes=True,payload_hashes=True,checkpoint_source_locked=True,
 lemma_counts=[5269,1594],softmax_axis_mock=True,reconstruction_mock=True,entropy_mock=True,
 cosine_mock=True,Torch_imported=False,model_executed=False,checkpoint_downloaded=False)
(P/'CHECKS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
