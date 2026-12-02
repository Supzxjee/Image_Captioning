"""NumPy/header adapter for the user-supplied Tam B/32 H5 caches; no Torch."""
from collections import Counter, OrderedDict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
from real_bank_data import read, save, sha
from data import vocabulary
from patch_data import DATA_SHA, COUNTS, check_features

MODEL = 'openai/clip-vit-base-patch32'
PRODUCER = 'https://github.com/vuthetam/image_captioning/tree/6f4b1941bcfd1436c80e55939159a690db0d91a1'


def text(value):
    return value.decode('utf-8') if isinstance(value, bytes) else str(value)


def check_header(f, expected_rows, reviewed_identity=False):
    if 'features' not in f or 'imgids' not in f:
        raise ValueError('B32 cache requires row-aligned features and imgids datasets')
    if 'complete' in f.attrs and not bool(f.attrs['complete']):
        raise ValueError('B32 cache is explicitly incomplete')
    if ('model_id' in f.attrs and text(f.attrs['model_id']) != MODEL) or ('model_id' not in f.attrs and not reviewed_identity):
        raise ValueError('B32 H5 model_id must be '+MODEL+'; actual='+repr(f.attrs.get('model_id'))+
                         '; features_shape='+str(f['features'].shape)+'; do not infer model from shape')
    if text(f.attrs.get('feature_layout', '')) != 'features[i] belongs to imgids[i]':
        raise ValueError('Unknown B32 H5 row/ID layout')
    x, ids = f['features'], f['imgids']
    if ids.ndim != 1 or ids.dtype.kind not in 'iu' or len(ids) != expected_rows:
        raise ValueError('B32 ID count/type differs from required Karpathy split')
    if x.shape not in ((len(ids), 49, 768), (len(ids), 50, 768)) or x.dtype != np.dtype('float16'):
        raise ValueError('Need FP16 raw CLIP B32 [N,49or50,768], not pooled/projected embeddings')
    if 'metadata_json' in f.attrs:
        meta = json.loads(text(f.attrs['metadata_json']))
        if meta.get('model_id', MODEL) != MODEL or meta.get('image_size', [224, 224]) != [224, 224]:
            raise ValueError('Cache metadata model/resolution differs')
        if meta.get('center_crop', False) or 'crop' in str(meta.get('preprocessing', '')).lower():
            raise ValueError('Crop cache cannot use unchanged normalized ROI coordinates')
    return int(x.shape[1])


def reviewed_cache_identity(path, f, expected_rows):
    """User-declared encoder, bound to reviewed data; not inferred from shape."""
    receipt = read(Path(__file__).with_name('B32_REVIEWED_CACHE.json'))
    path = Path(path)
    matches = [s for s in receipt['files'] if s['path'] == str(path)]
    if receipt['declared_model'] != MODEL or len(matches) != 1:
        raise ValueError('Missing model_id outside the reviewed user-declared B32 cache')
    spec = matches[0]
    check_header(f, expected_rows, reviewed_identity=True)
    if path.stat().st_size != spec['bytes'] or list(f['features'].shape) != spec['shape'] or str(f['features'].dtype) != spec['dtype']:
        raise ValueError('Reviewed B32 cache size/shape/dtype changed')
    ids = np.asarray(f['imgids'][:], np.int64)
    if hashlib.sha256(ids.tobytes()).hexdigest() != spec['imgids_sha256']:
        raise ValueError('Reviewed B32 imgids/order changed')
    for sample in spec['samples']:
        raw = np.asarray(f['features'][sample['row']])
        if hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest() != sample['sha256']:
            raise ValueError('Reviewed B32 feature sample changed')
        check_features(raw[None])
    return True


def prepare(cfg):
    """Keep original caption/vocab ordering; change only cache namespace/layout."""
    import h5py
    import full_data as base
    started = time.monotonic()
    out, root = Path(cfg['output']), Path(cfg['stage'])
    root.mkdir(parents=True, exist_ok=False)
    if sha(cfg['dataset_json']) != DATA_SHA:
        raise ValueError('Changed COCO JSON')
    ds = read(cfg['dataset_json']); all_rows = ds['images']
    if dict(Counter(r['split'] for r in all_rows)) != COUNTS:
        raise ValueError('Wrong Karpathy splits')
    by_imgid = {int(r['imgid']): r for r in all_rows}
    if len(by_imgid) != len(all_rows) or len({int(r['cocoid']) for r in all_rows}) != len(all_rows):
        raise ValueError('Duplicate Karpathy/COCO IDs')
    train = [r for r in all_rows if r['split'] in ('train', 'restval')]
    val = [r for r in all_rows if r['split'] == 'val']; rows = train+val
    if len(train) != base.TRAIN_IMAGES or len(val) != base.VALID_IMAGES:
        raise ValueError('Wrong TRAIN/VALID count')
    wanted = {int(r['cocoid']): i for i, r in enumerate(rows)}
    locations = np.full((len(rows), 2), -1, np.int32)
    paths = cfg['visual_files']
    if len(paths) != 2 or len(set(paths)) != 2:
        raise ValueError('Exactly train_visual_features.h5 and val_visual_features.h5 required')
    seen = set(); sources = []; golden = {}; tokens = None
    for number, (path, group_rows) in enumerate(zip(paths, (train, val))):
        path = Path(path)
        expected = {int(r['imgid']) for r in group_rows}
        with h5py.File(path, 'r') as f:
            reviewed = 'model_id' not in f.attrs and reviewed_cache_identity(path, f, len(expected))
            current = check_header(f, len(expected), reviewed_identity=reviewed)
            if tokens is not None and tokens != current:
                raise ValueError('TRAIN/VALID disagree on CLS/token layout')
            tokens = current
            stored = np.asarray(f['imgids'][:], np.int64)
            if len(set(map(int, stored))) != len(stored) or set(map(int, stored)) != expected:
                raise ValueError('H5 imgids do not exactly match Karpathy imgid split; no COCO-ID guessing')
            sample = set(map(int, stored[:4])) | set(map(int, stored[-4:]))
            if reviewed: sample.add(int(stored[len(stored)//2]))
            for k, raw_id in enumerate(stored):
                r = by_imgid[int(raw_id)]; coco = int(r['cocoid'])
                if coco in seen or coco not in wanted:
                    raise ValueError('Duplicate/foreign/TEST image in training visual sources')
                if 'filename' in f and text(f['filename'][k]) != r['filename']:
                    raise ValueError('H5 filename does not match Karpathy imgid')
                seen.add(coco); locations[wanted[coco]] = (number, k)
                if int(raw_id) in sample:
                    raw = np.asarray(f['features'][k]); check_features(raw[None])
                    golden[str(coco)] = hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()
            sources.append(dict(path=str(path.resolve()), bytes=path.stat().st_size,
                shape=list(f['features'].shape), dtype=str(f['features'].dtype),
                chunks=f['features'].chunks, compression=f['features'].compression,
                model_id=MODEL, model_identity_basis='user declaration + reviewed snapshot fingerprints' if reviewed else 'H5 model_id',
                encoder_independently_verified=False, cache_id_key='Karpathy imgid', split='train+restval' if number == 0 else 'val'))
        print('B32 H5 metadata:',number+1,'mapped',len(seen),'/',len(rows),flush=True)
    if seen != set(wanted) or (locations < 0).any():
        raise ValueError('Incomplete visual coverage')
    words = vocabulary(ds); lookup = {w: i for i, w in enumerate(words)}
    sequences = []; images = []; refs = []
    for j, r in enumerate(rows):
        for sent in r['sentences']:
            sequences.append(base.encode_tokens(sent['tokens'], lookup)); images.append(j)
        if j >= base.TRAIN_IMAGES:
            refs.append(dict(coco_id=int(r['cocoid']), references=[x['raw'] for x in r['sentences']]))
    arrays = dict(sequences=np.asarray(sequences, np.int32), caption_image=np.asarray(images, np.int32),
        ids=np.asarray([int(r['cocoid']) for r in rows], np.int64), locations=locations)
    if arrays['sequences'].shape != (base.TRAIN_EVENTS+base.VALID_EVENTS, 54) or int((arrays['caption_image'] < base.TRAIN_IMAGES).sum()) != base.TRAIN_EVENTS:
        raise ValueError('Caption exposure differs from original recipe')
    for n, v in arrays.items(): np.save(root/(n+'.npy'), v)
    save(root/'vocabulary.json', words); save(root/'validation_references.json', refs)
    if sha(root/'vocabulary.json') != read(Path(__file__).with_name('SMOKE_SOURCE.json'))['vocabulary_sha256']:
        raise ValueError('TRAIN vocabulary differs from original B16 recipe')
    profile = dict(model_id=MODEL, output='vision_model.last_hidden_state', raw_tokens=tokens,
        patches=49, raw_dim=768, image_size=[224,224], cls_removed=(tokens == 50),
        coordinate_assumption='Resize((224,224)), no crop; normalized boxes unchanged',
        producer_source=PRODUCER, exact_producer_revision_of_H5='NOT_INDEPENDENTLY_VERIFIED',
        model_identity_basis='H5 declaration or user-confirmed reviewed cache; see per-source basis',
        source_code_transform='BICUBIC, antialias=True, CLIP normalization',
        source_code_compute='CUDA FP16/autocast; stored FP16',
        differs_from_B16_producer='B16 metadata reported bilinear/FP32 compute; training recipe unchanged')
    manifest = dict(status='FULL_PATCH_METADATA_COMPLETE', schema='b32_tam_h5_patch_stream_v1',
        dataset_sha256=DATA_SHA, sources=sources, feature_profile=profile,
        train_images=base.TRAIN_IMAGES, train_caption_events=base.TRAIN_EVENTS,
        valid_images=base.VALID_IMAGES, valid_caption_events=base.VALID_EVENTS,
        files_sha256={p.name:sha(p) for p in root.iterdir() if p.is_file()},
        raw_selected_row_sha256=golden, test_features_used=False, feature_arrays_staged=False,
        seconds=time.monotonic()-started)
    save(root/'manifest.json',manifest); save(out/'stage_summary.json',manifest)
    save(out/'b32_cache_contract.json',dict(feature_profile=profile,sources=sources,
        sampled_row_sha256=golden,no_TEST_file_opened=True,geometry_provenance='producer-source assumption; actual extraction notebook/revision not supplied'))


class FeatureReader:
    """Small per-worker LRU, inherited batching; no full visual copy."""
    def __init__(self, root, capacity=256):
        from full_data import load_stage
        self.data,_,self.meta = load_stage(root,verify=False)
        if self.meta['schema'] != 'b32_tam_h5_patch_stream_v1' or self.meta['feature_profile']['patches'] != 49:
            raise ValueError('Wrong B32 stage')
        self.handles = {}; self.cache = OrderedDict(); self.capacity = capacity
    def get(self, image):
        import h5py
        image = int(image)
        if not 0 <= image < len(self.data['ids']): raise IndexError('Foreign visual image index')
        if image in self.cache:
            self.cache.move_to_end(image); return self.cache[image]
        file,row = map(int,self.data['locations'][image]); spec = self.meta['sources'][file]
        if file not in self.handles:
            p=Path(spec['path'])
            if p.stat().st_size != spec['bytes']: raise ValueError('Visual H5 size changed')
            self.handles[file]=h5py.File(p,'r',rdcc_nbytes=2*1024**2)
            if tuple(self.handles[file]['features'].shape)!=tuple(spec['shape']):
                raise ValueError('Visual H5 shape changed after preparation')
        raw=self.handles[file]['features'][row]
        expected=self.meta['raw_selected_row_sha256'].get(str(int(self.data['ids'][image])))
        if expected and hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()!=expected:
            raise ValueError('B32 sampled feature row changed')
        value=check_features(np.asarray(raw)[None])[0]
        self.cache[image]=value
        if len(self.cache)>self.capacity:self.cache.popitem(last=False)
        return value
    def close(self):
        self.cache.clear()
        for f in self.handles.values():f.close()
        self.handles.clear()
        for value in self.data.values():
            mapping=getattr(value,'_mmap',None)
            if mapping is not None and not mapping.closed:mapping.close()
