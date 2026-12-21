"""Host-safe package checks and tiny NumPy arithmetic mocks, no model imports."""
import ast,json,hashlib,math
from pathlib import Path
import numpy as np
P=Path(__file__).resolve().parent
n=json.loads((P/'M2_CE42_LEARNED_AGGREGATION_INSPECT_CPU_V2.ipynb').read_bytes())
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
assert 'reference=scores.double().softmax(dim=0)' in source
assert "kind+'_normalization_diagnostic.json'" in source
# Large-bank normalization guard: tiny FP32-scale drift passes, wrong axis fails.
reference=np.full((5269,150),1/5269,dtype=np.float64)
native=(reference*(1+3e-6)).astype(np.float32).astype(np.float64)
assert np.max(np.abs(native.sum(0)-1))>2e-6
assert np.allclose(native,reference,atol=1e-8,rtol=1e-4)
assert np.max(np.abs(native.sum(0)-1))<1e-4
wrong=np.full((5269,150),1/150,dtype=np.float64)
assert not np.allclose(wrong,reference,atol=1e-8,rtol=1e-4)
corrupt=native.copy();corrupt[0,0]+=.01
assert not np.allclose(corrupt,reference,atol=1e-8,rtol=1e-4)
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
 cosine_mock=True,large_bank_roundoff_mock=True,wrong_axis_rejected=True,corrupted_weight_rejected=True,
 Torch_imported=False,model_executed=False,checkpoint_downloaded=False)
(P/'CHECKS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result))
