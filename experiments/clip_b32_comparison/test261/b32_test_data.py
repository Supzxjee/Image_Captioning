"""Frozen B32 baseline v261 TEST metadata/staging; no neural imports."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from real_bank_data import read,save,sha
from data import vocabulary
from full_data import encode_tokens
from patch_data import DATA_SHA
import test199_data as shared

HERE=Path(__file__).resolve().parent
VERSION='ducanh2403/2-vi-cai-kia-qua-nhieu/261'
CHECKPOINT_SHA='18822f358b54b7807416edc245d9f4fffbcdfb47696bc3da4d7493662d1554be'
METHOD='visual_b32_text_b16_baseline_xe10_v1'
MODEL='openai/clip-vit-base-patch32'
TEST_SIZE=5000
TEST_PATH=Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-test-v-features-mscoco-14/test_visual_features.h5')
runtime_policy=shared.runtime_policy

def validate_lock(value):
    original=shared.lock()
    for key in ('expected_test_ids','test_id_sha256','beam_width','max_new_tokens','length_normalization','reranking'):
        if value[key]!=original[key]:raise ValueError('Changed fixed TEST cohort/decoding: '+key)
    expected=dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,epoch=10,updates=177110,method=METHOD,seed=42)
    if any(value.get(k)!=v for k,v in expected.items()):raise ValueError('Need exact B32 v261 best10')
    return value

def lock():
    value=shared.lock()
    value.update(schema='b32_baseline_v261_test5000_v1',source_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,
        epoch=10,updates=177110,method=METHOD,seed=42,training_commit='5eb012279e6fd0b5e47a56710ed5e3efa7449d2f')
    return validate_lock(value)

def checkpoint(root):
    root=Path(root);files=[root] if root.is_file() else sorted(root.rglob('best.bin'))
    matches=[p for p in files if p.is_file() and sha(p)==CHECKPOINT_SHA]
    if len(matches)!=1:raise ValueError('Need one exact v261 best.bin; no latest/other weights')
    return matches[0]

def validate_checkpoint_state(ck):
    state,identity=ck['state'],ck['identity']
    wanted=dict(epoch=11,batch_cursor=0,phase='train',updates=177110,caption_events=5667470,best_epoch=10)
    if any(state[k]!=v for k,v in wanted.items()) or [r['epoch'] for r in state['history']]!=list(range(1,11)):
        raise ValueError('Wrong B32 best10 checkpoint cursor/history')
    expected=dict(method=METHOD,seed=42,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,
        semantic_conditioning=False,sharing=False,sampler='image_grouped_42_plus_epoch')
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('Wrong B32 training identity')
    sealed=read(HERE/'BASELINE_TRAINING_LOCK.json')
    if identity['source']['sha256']!=sealed['source_sha256'] or identity['source']['commit']!=lock()['training_commit']:
        raise ValueError('Changed training source')
    if abs(state['best_CIDEr']-sealed['best_VALID_CIDEr'])>1e-12:raise ValueError('Wrong VALID-selected checkpoint')
    if identity['feature_profile']['patches']!=49 or identity['feature_profile']['raw_tokens']!=50:
        raise ValueError('Checkpoint is not the trained B32 visual model')
    names=ck['model'];prefixes=('core.project.','core.embedding.','core.decoder.','core.head.')
    if len(names)!=77 or any(not name.startswith(prefixes) for name in names):raise ValueError('Wrong baseline parameter keys')
    if tuple(names['core.embedding.weight'].shape)!=(10000,512):raise ValueError('Wrong TRAIN vocabulary')
    return lock()

def text(value):return value.decode('utf-8') if isinstance(value,bytes) else str(value)

def stage_test_features(cfg,rows,stage):
    path=Path(cfg['visual_h5'])
    if path!=TEST_PATH:raise ValueError('Use the user-declared exact B32 TEST path; no TRAIN/VALID scan')
    import h5py
    wanted={int(r['imgid']):i for i,r in enumerate(rows)}
    if len(wanted)!=len(rows):raise ValueError('Duplicate dataset TEST imgids')
    with h5py.File(path,'r',rdcc_nbytes=2*1024**2) as f:
        header=dict(path=str(path),bytes=path.stat().st_size,
            attrs={k:text(f.attrs[k]) for k in ('model_id','complete','feature_layout','metadata_json') if k in f.attrs},
            features_shape=list(f['features'].shape) if 'features' in f else None,
            features_dtype=str(f['features'].dtype) if 'features' in f else None,
            identity_basis='H5 model_id' if 'model_id' in f.attrs else 'User-declared B32 TEST dataset; not independently verified')
        save(Path(cfg['output'])/'b32_TEST_h5_header.json',header)
        print('B32 TEST header:',header,flush=True)
        if 'features' not in f or 'imgids' not in f:raise ValueError('Need features/imgids H5 datasets')
        if 'model_id' in f.attrs and text(f.attrs['model_id'])!=MODEL:raise ValueError('Conflicting TEST model_id')
        if 'complete' in f.attrs and not bool(f.attrs['complete']):raise ValueError('Explicitly incomplete TEST cache')
        if text(f.attrs.get('feature_layout',''))!='features[i] belongs to imgids[i]':raise ValueError('Unknown row layout')
        if 'metadata_json' in f.attrs:
            meta=json.loads(text(f.attrs['metadata_json']))
            if meta.get('model_id',MODEL)!=MODEL or meta.get('image_size',[224,224])!=[224,224] or meta.get('center_crop',False) or 'crop' in str(meta.get('preprocessing','')).lower():
                raise ValueError('Conflicting TEST model/resolution/crop metadata')
        features,raw_ids=f['features'],f['imgids']
        if features.shape!=(len(rows),50,768) or features.dtype!=np.float16 or raw_ids.shape!=(len(rows),) or raw_ids.dtype.kind not in 'iu':
            raise ValueError('Need B32 TEST FP16 [5000,50,768] and row-aligned integer imgids')
        ids=np.asarray(raw_ids[:],np.int64)
        if len(set(map(int,ids)))!=len(rows) or set(map(int,ids))!=set(wanted):raise ValueError('TEST imgids mismatch; no COCO-ID guessing')
        patches=np.lib.format.open_memmap(stage/'patches.npy',mode='w+',dtype=np.float16,shape=(len(rows),49,768))
        samples=[];seen=set()
        try:
            for start in range(0,len(rows),128):
                raw=np.asarray(features[start:min(start+128,len(rows))])
                if not np.isfinite(raw).all() or np.any(~np.any(raw[:,1:]!=0,axis=(1,2))):raise ValueError('Nonfinite or unwritten TEST features')
                for j,stored in enumerate(ids[start:start+len(raw)]):
                    index=wanted[int(stored)]
                    if index in seen:raise ValueError('Repeated TEST row')
                    if 'filename' in f and text(f['filename'][start+j])!=rows[index]['filename']:raise ValueError('TEST filename mismatch')
                    patches[index]=raw[j,1:]
                    if not np.array_equal(patches[index].view(np.uint16),raw[j,1:].view(np.uint16)):raise ValueError('Patch bytes changed')
                    if start+j in (0,len(rows)//2,len(rows)-1):samples.append(dict(row=start+j,sha256=hashlib.sha256(raw[j].tobytes()).hexdigest()))
                    seen.add(index)
                print('B32 TEST staged',len(seen),'/',len(rows),flush=True)
            if len(seen)!=len(rows):raise ValueError('Missing TEST feature coverage')
            patches.flush()
        finally:patches._mmap.close()
    return dict(**header,model_id=MODEL,encoder_independently_verified=False,selected_TEST_rows=len(rows),
        raw_tokens=50,patches=49,cls_removed=True,imgids_sha256=hashlib.sha256(ids.tobytes()).hexdigest(),samples=samples)

def prepare(cfg):
    if cfg.get('semantic') or not cfg.get('matched_baseline'):raise ValueError('Expected visual-only baseline TEST')
    started=time.monotonic();out=Path(cfg['output']);stage=Path(cfg['stage']);stage.mkdir(parents=True,exist_ok=False)
    locked=lock();weights=checkpoint(cfg['checkpoint_root'])
    if sha(cfg['dataset_json'])!=DATA_SHA:raise ValueError('Changed Karpathy dataset JSON')
    ds=read(cfg['dataset_json']);rows=shared.selected_test_rows(ds,locked);words=vocabulary(ds);lookup={w:i for i,w in enumerate(words)}
    save(out/'vocabulary.json',words)
    if sha(out/'vocabulary.json')!=read(HERE/'SMOKE_SOURCE.json')['vocabulary_sha256']:raise ValueError('Changed TRAIN vocabulary')
    save(out/'test_references.json',[dict(coco_id=int(r['cocoid']),references=[s['raw'] for s in r['sentences']]) for r in rows])
    sequences=[];caption_image=[]
    for i,r in enumerate(rows):
        for sentence in r['sentences']:sequences.append(encode_tokens(sentence['tokens'],lookup));caption_image.append(i)
    np.save(stage/'sequences.npy',np.asarray(sequences,np.int32));np.save(stage/'caption_image.npy',np.asarray(caption_image,np.int32))
    np.save(stage/'ids.npy',np.asarray([r['cocoid'] for r in rows],np.int64))
    source=stage_test_features(cfg,rows,stage)
    receipt=dict(status='B32_BASELINE_TEST_STAGE_COMPLETE',method=METHOD,images=len(rows),caption_events=len(sequences),sources=[source],
        dataset_sha256=DATA_SHA,training=False,TRAIN_VALID_features_read=False,seconds=time.monotonic()-started,
        stage_files_sha256={p.name:sha(p) for p in stage.iterdir() if p.is_file()},
        output_files_sha256={n:sha(out/n) for n in ('vocabulary.json','test_references.json')})
    save(out/'stage_receipt.json',receipt);save(out/'test_lock.json',dict(**locked,checkpoint=str(weights),stage_receipt_sha256=sha(out/'stage_receipt.json')))

def load(cfg,verify=True):
    out=Path(cfg['output']);stage=Path(cfg['stage']);receipt=read(out/'stage_receipt.json');locked=validate_lock(read(out/'test_lock.json'))
    if receipt['status']!='B32_BASELINE_TEST_STAGE_COMPLETE' or receipt['method']!=METHOD or receipt['images']!=TEST_SIZE or receipt['TRAIN_VALID_features_read']:
        raise ValueError('Wrong B32 TEST stage')
    if locked['stage_receipt_sha256']!=sha(out/'stage_receipt.json'):raise ValueError('Changed stage receipt')
    if verify:
        for folder,key in ((stage,'stage_files_sha256'),(out,'output_files_sha256')):
            for name,digest in receipt[key].items():
                if Path(name).name!=name or sha(folder/name)!=digest:raise ValueError('Changed staged TEST data '+name)
    data={name:np.load(stage/(name+'.npy'),mmap_mode='r',allow_pickle=False) for name in ('patches','ids','sequences','caption_image')}
    if data['patches'].shape!=(TEST_SIZE,49,768) or data['ids'].tolist()!=locked['expected_test_ids']:raise ValueError('Wrong B32 staged shape/IDs')
    return data,read(out/'vocabulary.json'),receipt,locked
