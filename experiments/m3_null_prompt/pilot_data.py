"""Metadata and NumPy contracts only. No Torch/model/scorer imports."""
import hashlib
import json
from pathlib import Path
import numpy as np
from real_bank_data import read,save,sha

VERSION='ducanh3/notebook7bc83c4c76/202'
CHECKPOINT_SHA='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
VOCABULARY_SHA='cc5f48afa9e471c7a8fd9e30ac58df2e47a54fbf4c0e86b6e0e340006b1601fd'
SEED=20261129
UPDATES=500
BATCH=32
MICRO=8
VALID_SIZE=1000


def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':'),sort_keys=True).encode()).hexdigest()


def cohorts(train_ids, valid_ids):
    train_ids,valid_ids=np.asarray(train_ids),np.asarray(valid_ids)
    if (len(train_ids)!=113287 or len(set(map(int,train_ids)))!=113287
            or len(valid_ids)!=5000 or len(set(map(int,valid_ids)))!=5000
            or set(map(int,train_ids)) & set(map(int,valid_ids))):
        raise ValueError('Wrong full TRAIN/VALID cohort or overlap')
    rng=np.random.default_rng(SEED)
    train=rng.permutation(len(train_ids))[:UPDATES*BATCH]
    valid=np.sort(rng.permutation(len(valid_ids))[:VALID_SIZE])
    return dict(seed=SEED,train_rows=train.tolist(),valid_rows=valid.tolist(),
                train_ids=train_ids[train].astype(int).tolist(),valid_ids=valid_ids[valid].astype(int).tolist())


def prepare(cfg):
    from full_epoch_data import prepare as prepare_full
    import test199_data
    if sha(cfg['dataset_json'])!=test199_data.DATA_SHA:
        raise ValueError('Changed original Karpathy JSON')
    prepare_full(cfg)
    out=Path(cfg['output']);roots=list(map(Path,cfg['train_roots']))
    tids=np.concatenate([np.load(p/'pilot_ids.npy',allow_pickle=False) for p in roots])
    vids=np.load(Path(cfg['stage'])/'ids.npy',allow_pickle=False)
    metadata=read(cfg['dataset_json'])['images']
    expected_train={int(r['cocoid']) for r in metadata if r['split'] in ('train','restval')}
    expected_valid={int(r['cocoid']) for r in metadata if r['split']=='val'}
    if set(map(int,tids))!=expected_train or set(map(int,vids))!=expected_valid:
        raise ValueError('TRAIN/VALID split differs from metadata')
    value=cohorts(tids,vids);value['sha256']=digest(value)
    save(out/'cohort.json',value)
    for root in roots:
        s=np.load(root/'pilot_sequences.npy',mmap_mode='r',allow_pickle=False)
        if s.ndim!=2 or len(s)!=len(np.load(root/'pilot_ids.npy',allow_pickle=False)) or s.dtype.kind not in 'iu':
            raise ValueError('Expected cached first TRAIN reference sequence per image')
    cfg['cohort_sha256']=value['sha256']
    cfg['vocabulary_sha256']=sha(out/'vocabulary.json')
    if cfg['vocabulary_sha256']!=VOCABULARY_SHA:
        raise ValueError('Cache vocabulary differs from the exact v202 parent vocabulary')
    save(out/'pilot_cache_binding.json',dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,
         cohort_sha256=value['sha256'],cache_manifest_sha256=cfg['cache_manifest_sha256'],
         vocabulary_sha256=cfg['vocabulary_sha256'],patch_copies=False,feature_extraction=False,
         scope='TRAIN adaptation, VALID-only evaluation. Old test_lock is the inherited VALID cache lock, not parent weight provenance.'))


def validate_cohort(value):
    raw={k:v for k,v in value.items() if k!='sha256'}
    if (digest(raw)!=value['sha256'] or value['seed']!=SEED
            or len(value['train_rows'])!=UPDATES*BATCH or len(value['valid_rows'])!=VALID_SIZE
            or len(set(value['train_ids']))!=UPDATES*BATCH or len(set(value['valid_ids']))!=VALID_SIZE
            or set(value['train_ids']) & set(value['valid_ids'])):
        raise ValueError('Changed/overlapping pilot cohort')
    return value


def checkpoint_file(root):
    root=Path(root)
    candidates=[root] if root.is_file() else list(root.rglob('pilot_checkpoint.bin'))
    found=[p for p in candidates if p.is_file() and sha(p)==CHECKPOINT_SHA]
    if len(found)!=1:raise ValueError('Need exactly one exact v202 exported pilot_checkpoint.bin')
    return found[0]
