"""TEST contracts bound to a completed CE output before model loading."""
from pathlib import Path
from real_bank_data import read,save,sha
import test199_data as shared
HERE=Path(__file__).resolve().parent
BIND=read(HERE/'CE_BINDING.json')
VERSION=BIND['version'];CHECKPOINT_SHA=BIND['sha256'];SEED=BIND['identity']['seed'];EPOCH=BIND['epoch']
METHOD='matched_visual_parallel3_xe10_v1';runtime_policy=shared.runtime_policy
def validate_lock(value):
 original=shared.lock()
 for k in ['expected_test_ids','test_id_sha256','beam_width','max_new_tokens','length_normalization','reranking']:
  if value[k]!=original[k]:raise ValueError('Changed fixed TEST cohort or beam rule')
 expected=dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,epoch=EPOCH,updates=EPOCH*17711,method=METHOD,seed=SEED)
 if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Wrong bound baseline CE checkpoint')
 return value
def lock():
 v=shared.lock();v.update(schema='matched_visual_parallel3_test5000_v1',source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,epoch=EPOCH,updates=EPOCH*17711,method=METHOD,seed=SEED,training_commit=BIND['identity']['source']['commit'])
 return validate_lock(v)
def checkpoint(root):
 root=Path(root);files=[root] if root.is_file() else sorted(root.rglob('best.bin'))
 matches=[p for p in files if p.is_file() and sha(p)==CHECKPOINT_SHA]
 if not matches:raise ValueError('No exact VALID-selected baseline CE best.bin')
 return min(matches,key=lambda p:(len(p.parts),str(p)))
def validate_checkpoint_state(ck):
 s=ck['state'];i=ck['identity'];wanted=dict(epoch=EPOCH+1,batch_cursor=0,phase='train',updates=EPOCH*17711,caption_events=EPOCH*566747,best_epoch=EPOCH)
 if any(s.get(k)!=v for k,v in wanted.items()) or [x['epoch'] for x in s['history']]!=list(range(1,EPOCH+1)):raise ValueError('Wrong best checkpoint cursor/history')
 if i!=BIND['identity'] or abs(s['best_CIDEr']-BIND['CIDEr'])>1e-12:raise ValueError('Bound CE identity or VALID score changed')
 names=ck['model'];prefixes=('core.project.','core.embedding.','core.decoder.','core.head.')
 if len(names)!=77 or any(not k.startswith(prefixes) for k in names):raise ValueError('Need visual-only baseline, no semantic modules')
 if tuple(names['core.embedding.weight'].shape)!=(10000,512):raise ValueError('Wrong vocabulary')
 return lock()
def prepare(cfg):
 if cfg.get('semantic') or not cfg.get('matched_baseline'):raise ValueError('Need matched visual-only baseline')
 shared.prepare(cfg,locked=lock(),weight_path=checkpoint(cfg['checkpoint_root']))
 out=Path(cfg['output']);r=read(out/'stage_receipt.json');r['method']=METHOD;save(out/'stage_receipt.json',r)
 v=read(out/'test_lock.json');v['stage_receipt_sha256']=sha(out/'stage_receipt.json');save(out/'test_lock.json',v)
def load(cfg,verify=True):
 v=shared.load(cfg,verify=verify,validator=validate_lock)
 if v[2].get('method')!=METHOD:raise ValueError('Wrong baseline stage')
 return v
