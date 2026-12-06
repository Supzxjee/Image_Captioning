"""USER-RUN CPU metadata staging. Readonly patches; no visual/model inference."""
import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zipfile
import numpy as np
from audit_common import DATA_SHA, VOCAB_SHA, N, SEED, RULE, WEIGHT_SHA, choose_ids, digest, read, save, sha

HERE = Path(__file__).resolve().parent


def mount(cfg):
    from semantic_data import ARRAYS
    root = Path(cfg['cache_root']).resolve(); out = Path(cfg['output']); base = Path(cfg['metadata_root'])
    spec = read(root/'cache_manifest.json'); expected = read(HERE/'CACHE_PARTS.json')
    if (spec['schema'] != 'csa_scst_full_dataset_v1' or spec['train_images'] != 113287
            or spec['valid_images'] != 5000 or spec['test_used'] or len(spec['parts']) != 3
            or spec['ordered_train_ids_sha256'] != expected['ids_sha256']):
        raise ValueError('Wrong frozen full cache')
    bundle = root/'cache_metadata_zip.bin'
    if sha(bundle) != spec['bundle_sha256']: raise ValueError('Changed metadata bundle')
    roots = []; all_ids = []; vectors = set(); source_files = {}
    with zipfile.ZipFile(bundle) as archive:
        for part, exp in zip(spec['parts'], expected['parts'], strict=True):
            if any(part.get(k) != v for k, v in exp.items()): raise ValueError('Changed source cache part')
            number = exp['part']; raw = archive.read(f"part{number}/{exp['receipt_name']}")
            if hashlib.sha256(raw).hexdigest() != exp['receipt_sha256']: raise ValueError('Changed receipt')
            receipt = json.loads(raw); files = receipt['files_sha256']
            if receipt['test_used'] or set(files) != set(part['files']): raise ValueError('Wrong cache scope')
            dest = base/f'part{number}'; dest.mkdir(parents=True)
            names = ['train/pilot_ids.npy', 'train/pilot_patches.npy', 'train/sem_text_vectors.npy']
            names += [f'train/sem_{name}.npy' for name in ARRAYS]
            if number == 0: names += ['vocabulary.json', 'chair.py', 'chair.pkl', 'java8.tar.gz']
            for name in names:
                entry = part['files'][name]; target = dest/name
                if entry['sha256'] != files[name] or not target.resolve().is_relative_to(dest.resolve()):
                    raise ValueError('Unsafe or changed cache mapping')
                target.parent.mkdir(parents=True, exist_ok=True)
                if name == 'train/pilot_patches.npy':
                    filename = f'part{number}_train_pilot_patches.npy'
                    source = (root/filename).resolve(strict=True)
                    if entry.get('file') != filename or not source.is_relative_to(root): raise ValueError('Bad patch path')
                    target.symlink_to(source)
                else:
                    member = f'part{number}/{name}'
                    if entry.get('bundle') != bundle.name or entry.get('member') != member: raise ValueError('Bad metadata path')
                    with archive.open(member) as src, target.open('xb') as dst: shutil.copyfileobj(src, dst, 8 << 20)
                    if sha(target) != files[name]: raise ValueError('Changed metadata '+name)
                source_files[f'part{number}/{name}'] = files[name]
            train = dest/'train'; ids = np.load(train/'pilot_ids.npy', allow_pickle=False)
            size = exp['train_stop']-exp['train_start']
            patches = np.load(train/'pilot_patches.npy', mmap_mode='r', allow_pickle=False)
            if (ids.shape != (size,) or ids.dtype.kind not in 'iu' or digest_list(ids.tolist()) != exp['ids_sha256']
                    or patches.shape != (size,196,768) or patches.dtype != np.float16
                    or patches.offset+patches.nbytes != (train/'pilot_patches.npy').stat().st_size):
                raise ValueError('Wrong ID/patch header')
            for name, (shape, dtype) in ARRAYS.items():
                a = np.load(train/f'sem_{name}.npy', mmap_mode='r', allow_pickle=False)
                if a.shape != (size,*shape) or a.dtype != dtype: raise ValueError('Wrong semantic header')
            vectors.add(sha(train/'sem_text_vectors.npy'))
            all_ids.extend(map(int, ids)); roots.append(str(train))
            print('Verified TRAIN metadata shard', number, '; patches remain mounted readonly.', flush=True)
    if len(vectors) != 1 or len(set(all_ids)) != 113287 or digest_list(all_ids) != expected['ids_sha256']:
        raise ValueError('Changed full TRAIN/text order')
    shutil.copyfile(base/'part0/vocabulary.json', out/'vocabulary.json')
    if sha(out/'vocabulary.json') != VOCAB_SHA: raise ValueError('Wrong vocabulary')
    chair = Path(cfg['chair']); chair.mkdir()
    for name in ('chair.py','chair.pkl'): shutil.copyfile(base/'part0'/name, chair/name)
    with tarfile.open(base/'part0/java8.tar.gz') as archive: archive.extractall(out/'jre', filter='data')
    java, = (out/'jre').rglob('bin/java')
    save(out/'environment.json', dict(java=str(java)))
    cfg['train_roots'] = roots
    save(out/'cache_binding.json', dict(manifest_sha256=sha(root/'cache_manifest.json'), bundle_sha256=sha(bundle),
         files_sha256=source_files, patches_copied=False, full_patch_sha_rehashed=False,
         headers_sizes_readonly_mapping_checked=True, VALID_TEST_arrays_materialized=False))
    return all_ids


def digest_list(ids):
    return hashlib.sha256(json.dumps(ids, separators=(',', ':')).encode()).hexdigest()


def prepare(cfg):
    import ijson
    if sha(cfg['dataset_json']) != DATA_SHA: raise ValueError('Wrong Karpathy metadata')
    out = Path(cfg['output']); ids = mount(cfg); wanted = choose_ids(ids); train = {}; forbidden = set()
    with Path(cfg['dataset_json']).open('rb') as stream:
        for image in ijson.items(stream, 'images.item', use_float=True):
            i = int(image['cocoid']); split = image['split']
            if split in ('train','restval'):
                if i in train: raise ValueError('Duplicate TRAIN ID')
                refs = [' '.join(s['tokens']) for s in image['sentences']]
                if not refs or any(not text for text in refs): raise ValueError('Empty references')
                train[i] = dict(image_id=i, source_split=split, filename=image['filename'], references=refs,
                                chair_references=[s['raw'] for s in image['sentences']])
            elif split in ('val','test'): forbidden.add(i)
            else: raise ValueError('Unknown Karpathy split')
    if set(train) != set(ids) or set(ids) & forbidden: raise ValueError('Cache/Karpathy scope differs')
    rows = {i:j for j,i in enumerate(ids)}
    cohort = dict(seed=SEED, size=N, selection='lowest SHA256(seed:image_id), no replacement',
                  ids=wanted, train_rows=[rows[i] for i in wanted],
                  split_counts=dict(Counter(train[i]['source_split'] for i in wanted)),
                  records=[train[i] for i in wanted], data_sha256=DATA_SHA,
                  checkpoint_sha256=WEIGHT_SHA, protocol_sha256=sha(HERE/'PROTOCOL.md'), rules=RULE)
    cohort['sha256'] = digest(cohort); save(out/'cohort.json', cohort)
    save(out/'references_selected.json', {str(i):train[i]['references'] for i in wanted})
    with gzip.open(out/'references_train_raw.json.gz', 'wt', encoding='utf-8') as stream:
        json.dump({str(i):r['references'] for i,r in sorted(train.items())}, stream, ensure_ascii=False)
    save(out/'generation_lock.json', dict(cohort_sha256=cohort['sha256'], candidate_images=N, beam=5,
         maximum_new_tokens=20, eval=True, precision='FP32; TF32 off', rerank=False, training=False,
         created_before_model_load=True, source_hashes=cfg['source_hashes']))
    print('LOCKED', N, 'TRAIN IDs before model loading;', cohort['split_counts'], flush=True)
    return cfg


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('config'); a = p.parse_args()
    cfg = prepare(read(a.config)); save(a.config,cfg)
