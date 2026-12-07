"""Dynamic CE43 binding with fixed baseline architecture and TEST contract."""
from pathlib import Path
from real_bank_data import read,save,sha
import test199_data as shared
HERE=Path(__file__).resolve().parent
B=read(HERE/'CE_BINDING.json')
VERSION=B['version'];CHECKPOINT_SHA=B['sha256'];METHOD='matched_visual_parallel3_xe10_v1'
runtime_policy=shared.runtime_policy
def validate_lock(value):
    original=shared.lock()
    for k in ('expected_test_ids','test_id_sha256','beam_width','max_new_tokens','length_normalization','reranking'):
        if value[k]!=original[k]:raise ValueError('Changed TEST cohort/decoding '+k)
    expected=dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,epoch=B['epoch'],updates=17711*B['epoch'],method=METHOD,seed=43)
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Foreign CE43 baseline lock')
    return value
def lock():
    value=shared.lock();value.update(schema='matched_visual_parallel3_test5000_v1',source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,epoch=B['epoch'],updates=17711*B['epoch'],method=METHOD,seed=43,training_commit=B['identity']['source']['commit'])
    return validate_lock(value)
def checkpoint(root):
    p=Path(root);files=[p] if p.is_file() else list(p.rglob('best.bin'))
    good=[x for x in files if sha(x)==CHECKPOINT_SHA]
    if len(good)!=1:raise ValueError('Need exact VALID-selected CE43 best.bin')
    return good[0]
def validate_checkpoint_state(ck):
    s=ck['state'];e=B['epoch']
    wanted=dict(epoch=e+1,batch_cursor=0,phase='train',updates=e*17711,caption_events=e*566747,best_epoch=e)
    if any(s[k]!=v for k,v in wanted.items()) or s['history']!=B['history'][:e]:raise ValueError('Wrong best checkpoint state/history')
    if ck['identity']!=B['identity'] or abs(s['best_CIDEr']-B['CIDEr'])>1e-12:raise ValueError('Wrong CE43 identity/VALID result')
    names=ck['model'];prefixes=('core.project.','core.embedding.','core.decoder.','core.head.')
    if len(names)!=77 or any(not k.startswith(prefixes) for k in names) or tuple(names['core.embedding.weight'].shape)!=(10000,512):raise ValueError('Wrong baseline architecture')
    return lock()
def prepare(cfg):
    if cfg.get('semantic') or not cfg.get('matched_baseline'):raise ValueError('Need visual-only baseline TEST')
    shared.prepare(cfg,locked=lock(),weight_path=checkpoint(cfg['checkpoint_root']))
    out=Path(cfg['output']);r=read(out/'stage_receipt.json');r['method']=METHOD;save(out/'stage_receipt.json',r)
    v=read(out/'test_lock.json');v['stage_receipt_sha256']=sha(out/'stage_receipt.json');save(out/'test_lock.json',v)
def load(cfg,verify=True):
    values=shared.load(cfg,verify=verify,validator=validate_lock)
    if values[2].get('method')!=METHOD:raise ValueError('Wrong baseline stage')
    return values
