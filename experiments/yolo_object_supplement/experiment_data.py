"""Frozen experiment metadata/prediction selection; no Torch/model/scorer imports."""
from copy import deepcopy
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
import zipfile
import numpy as np
from real_bank_data import read, save, sha
from semantic_data import ARRAYS, record_arrays
from coverage_data import selected_mapping, yolo_regions, YOLO_SHA, canonical_sha
from audit_data import iou
from captioning.upt_prompts import noun

HERE = Path(__file__).resolve().parent
VERSION = 'ducanh3/notebook7bc83c4c76/202'
CHECKPOINT_SHA = '5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
VOCAB_SHA = 'cc5f48afa9e471c7a8fd9e30ac58df2e47a54fbf4c0e86b6e0e340006b1601fd'
POLICY = dict(confidence_min=.70, max_added=2, total_object_cap=8, new_classes_only=True, duplicate_IoU=.80)


def checkpoint_file(root):
    root = Path(root)
    files = [root] if root.is_file() else list(root.rglob('pilot_checkpoint.bin'))
    found = [p for p in files if p.is_file() and sha(p) == CHECKPOINT_SHA]
    if len(found) != 1:
        raise ValueError('Need exactly one v202 export with the pinned SHA; no fallback')
    return found[0]


def supplement(native, regions, texts):
    expected = {'coco_id', 'filename', 'group', 'roi_count', 'source_mode', 'objects', 'relations', 'counts'}
    if set(native) != expected or len(native['objects']) > 8 or len(native['relations']) > 3:
        raise ValueError('Prediction-only native schema/caps required; no reference/GT fields')
    names = {o['label'] for o in native['objects']}
    used = {o['roi'] for o in native['objects']}
    decisions = Counter()
    candidates = []
    selected_boxes = [o['roi_bbox'] for o in native['objects']]
    for r in sorted(regions, key=lambda r: (-r['confidence'], r['roi'])):
        if r['confidence'] < POLICY['confidence_min']:
            decisions['below_confidence'] += 1
        elif r['label'] in names:
            decisions['class_already_present'] += 1
        elif r['roi'] in used:
            decisions['ROI_already_used'] += 1
        elif any(iou(r['bbox'], b) >= POLICY['duplicate_IoU'] for b in selected_boxes):
            decisions['near_duplicate_box'] += 1
        elif noun(r['label']) not in texts:
            decisions['missing_existing_text_embedding'] += 1
        else:
            names.add(r['label'])
            candidates.append(r)
            selected_boxes.append(r['bbox'])
    space = min(POLICY['max_added'], 8 - len(native['objects']))
    added = candidates[:space]
    out = deepcopy(native)
    for r in added:
        instance = 'yolo_add_' + hashlib.sha256((native['filename'] + ':' + str(r['roi'])).encode()).hexdigest()[:16]
        if any(o['instance_id'] == instance for o in out['objects']):
            raise ValueError('Added instance collision')
        out['objects'].append(dict(instance_id=instance, label=r['label'], roi=r['roi'], text=noun(r['label']),
                                  confidence=r['confidence'], bbox=r['bbox'], roi_bbox=r['bbox']))
    # Other fields retain original native source provenance; actual candidate counts are recorded separately.
    return out, dict(added=added, eligible_new_classes=len(candidates), skipped=dict(decisions),
                     native_count=len(native['objects']), candidate_count=len(out['objects']), policy=POLICY)


def check_preserved(before, after, native_count):
    changes = {'object_text_id', 'object_box', 'object_weights', 'object_valid'}
    for name in before:
        if name not in changes:
            np.testing.assert_array_equal(before[name], after[name])
        else:
            np.testing.assert_array_equal(before[name][:native_count], after[name][:native_count])
    count = int(after['object_valid'].sum())
    if count < native_count or count > min(8, native_count + 2):
        raise ValueError('Unexpected object slot change')
    for name in changes:
        np.testing.assert_array_equal(before[name][count:], after[name][count:])


def mount_valid(cfg):
    dataset, out = Path(cfg['cache_root']).resolve(), Path(cfg['output'])
    expected = read(HERE / 'CACHE_PARTS.json')
    manifest = read(dataset / 'cache_manifest.json')
    if (manifest['schema'] != 'csa_scst_full_dataset_v1' or manifest['train_images'] != 113287
            or manifest['valid_images'] != 5000 or manifest['test_used']
            or manifest['ordered_train_ids_sha256'] != expected['ids_sha256']):
        raise ValueError('Wrong full cache scope')
    for part, exp in zip(manifest['parts'], expected['parts'], strict=True):
        if any(part.get(k) != v for k, v in exp.items()):
            raise ValueError('Changed cache part identity')
    bundle = dataset / 'cache_metadata_zip.bin'
    if sha(bundle) != manifest['bundle_sha256']:
        raise ValueError('Changed metadata bundle')
    part = manifest['parts'][0]
    base = Path(cfg['metadata_root']); base.mkdir(parents=True)
    with zipfile.ZipFile(bundle) as archive:
        raw = archive.read('part0/scst_cache_receipt.json')
        if hashlib.sha256(raw).hexdigest() != expected['parts'][0]['receipt_sha256']:
            raise ValueError('Wrong original Part0 receipt')
        receipt = json.loads(raw)
        files = receipt['files_sha256']
        names = [n for n in files if n.startswith('valid/')]
        names += ['test_lock.json', 'test_references.json', 'vocabulary.json', 'reference_ptb.json', 'java8.tar.gz', 'chair.py', 'chair.pkl']
        for name in names:
            target = base / name
            if not target.resolve().is_relative_to(base.resolve()):
                raise ValueError('Unsafe cache member')
            target.parent.mkdir(parents=True, exist_ok=True)
            entry = part['files'][name]
            if entry['sha256'] != files[name]:
                raise ValueError('Metadata mapping digest mismatch')
            if name == 'valid/patches.npy':
                if entry.get('file') != 'part0_valid_patches.npy':
                    raise ValueError('Wrong VALID patch mapping')
                source = (dataset / entry['file']).resolve(strict=True)
                if not source.is_relative_to(dataset):
                    raise ValueError('Patch outside dataset')
                target.symlink_to(source)
            else:
                if entry.get('bundle') != bundle.name or entry.get('member') != 'part0/' + name:
                    raise ValueError('Wrong metadata mapping')
                with archive.open(entry['member']) as src, target.open('xb') as dst:
                    shutil.copyfileobj(src, dst, length=8 << 20)
                if sha(target) != files[name]:
                    raise ValueError('Changed VALID metadata: ' + name)
    stage = base / 'valid'
    patches = np.load(stage / 'patches.npy', mmap_mode='r', allow_pickle=False)
    if patches.shape != (5000, 196, 768) or patches.dtype != np.float16 or patches.offset + patches.nbytes != (stage / 'patches.npy').stat().st_size:
        raise ValueError('Wrong readonly VALID patch header/size')
    for name in ('vocabulary.json', 'test_references.json'):
        shutil.copyfile(base / name, out / name)
    shutil.copyfile(base / 'test_lock.json', out / 'validation_cache_lock.json')
    if sha(out / 'vocabulary.json') != VOCAB_SHA:
        raise ValueError('Wrong v202 vocabulary')
    chair = Path(cfg['chair']); chair.mkdir()
    for name in ('chair.py', 'chair.pkl'):
        shutil.copyfile(base / name, chair / name)
    with tarfile.open(base / 'java8.tar.gz') as archive:
        archive.extractall(out / 'jre', filter='data')
    java, = (out / 'jre').rglob('bin/java')
    save(out / 'environment.json', dict(java=str(java), cached=True))
    cfg.update(stage=str(stage), cached_reference_ptb=str(base / 'reference_ptb.json'))
    save(out / 'cache_binding.json', dict(dataset_manifest_sha256=sha(dataset / 'cache_manifest.json'),
         part0_receipt_sha256=expected['parts'][0]['receipt_sha256'], metadata_bundle_sha256=manifest['bundle_sha256'],
         VALID_metadata_sha256={n: files[n] for n in names}, patch_copies=False, TRAIN_arrays_staged=False,
         patch_full_SHA_rehashed=False, patch_header_size_dataset_mapping_checked=True, old_cache_lock_not_weight_provenance=True))


def prepare(cfg):
    import ijson
    out = Path(cfg['output'])
    mount_valid(cfg)
    lock = read(HERE / 'VALID_LOCK.json')
    stage = Path(cfg['stage'])
    ids = np.load(stage / 'ids.npy', allow_pickle=False)
    if ids[lock['valid_rows']].tolist() != lock['valid_ids'] or len(set(lock['valid_ids'])) != 1000:
        raise ValueError('Wrong fixed VALID1000 order')
    if set(ids.tolist()) != set(read(out / 'validation_cache_lock.json')['expected_test_ids']):
        raise ValueError('Full VALID5000 IDs differ from cache lock')
    from audit_data import DATA_SHA
    if sha(cfg['dataset_json']) != DATA_SHA:
        raise ValueError('Wrong Karpathy metadata')
    metadata = {}; wanted = set(lock['valid_ids'])
    with Path(cfg['dataset_json']).open('rb') as stream:
        for row in ijson.items(stream, 'images.item', use_float=True):
            identity = int(row['cocoid'])
            if identity in wanted:
                if identity in metadata or row['split'] != 'val':
                    raise ValueError('Non-VALID or repeated selected image')
                metadata[identity] = dict(filename=row['filename'])
    if set(metadata) != set(lock['valid_ids']):
        raise ValueError('Missing selected Karpathy VALID')
    prompt_lock = read(HERE / 'PROMPT175_LOCK.json')
    found = [p.parent for p in Path(cfg['prompt_root']).rglob('cache_receipt.json') if sha(p) == prompt_lock['cache_receipt_sha256']]
    if len(found) != 1:
        raise ValueError('Mount exact native175')
    root = found[0]
    for name, expected in prompt_lock['files'].items():
        if sha(root / name) != expected:
            raise ValueError('Changed native175 metadata')
    texts = read(root / 'prompt_texts.json')
    source_vectors_sha = read(HERE / 'TEXT_VECTOR_LOCK.json')['prompt_embeddings.npy']
    if sha(root / 'prompt_embeddings.npy') != source_vectors_sha or sha(stage / 'sem_text_vectors.npy') != source_vectors_sha:
        raise ValueError('Text embedding bytes/space differ between175 and frozen cache')
    if len(texts) != 410:
        raise ValueError('Expected410 original text vectors')
    native = {}
    with (root / 'prompt_links.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row = json.loads(line)
            if row['coco_id'] in metadata:
                if row['coco_id'] in native or row['group'] != 'val' or row['filename'] != metadata[row['coco_id']]['filename']:
                    raise ValueError('Changed/repeated VALID native row')
                native[row['coco_id']] = row
    if set(native) != set(metadata):
        raise ValueError('Incomplete native VALID rows')
    detections = selected_mapping(cfg['detections'], {r['filename'] for r in native.values()}, YOLO_SHA)
    arrays = {name: np.load(stage / ('sem_' + name + '.npy'), mmap_mode='r', allow_pickle=False) for name in ARRAYS}
    dest = out / 'augmented_inputs'; dest.mkdir()
    changed = []; additions = []; encoded = []
    # Pixel dimensions come from JPEG headers; no instance annotations are loaded for selection.
    from PIL import Image
    for index, identity in zip(lock['valid_rows'], lock['valid_ids']):
        row = native[identity]; filename = row['filename']
        # The original COCO dataset provides image files; only JPEG headers are read.
        coco = Path(cfg['dataset_json']).parent
        split = 'train2014' if 'train2014' in filename else 'val2014'
        candidates = [coco / 'images' / split / filename, coco / split / filename, coco / filename, coco / split / split / filename]
        image_file = next((p for p in candidates if p.is_file()), None)
        if image_file is None:
            raise FileNotFoundError('Need mounted COCO JPEG for dimensions: ' + filename)
        with Image.open(image_file) as image:
            width, height = image.size
        regions = yolo_regions(detections[filename], width, height)
        raw = detections[filename] if isinstance(detections[filename], list) else detections[filename]['objects']
        for r in regions:
            r['label'] = ' '.join(raw[r['source_index']]['label'].lower().replace('_', ' ').split())
        if row['roi_count'] != (len(regions) or 1):
            raise ValueError('YOLO/native ROI count differs')
        for obj in row['objects']:
            region = regions[obj['roi']]
            if region['label'] != obj['label'] or not np.allclose(region['bbox'], obj['roi_bbox'], atol=1e-6, rtol=0):
                raise ValueError('Original ROI reconstruction differs')
        baseline = record_arrays(row, texts)
        for name, array in baseline.items():
            np.testing.assert_array_equal(array, arrays[name][index])
        candidate, receipt = supplement(row, regions, texts)
        after = record_arrays(candidate, texts)
        check_preserved(baseline, after, len(row['objects']))
        encoded.append(after)
        if receipt['added']:
            changed.append(identity)
        additions.append(dict(coco_id=identity, filename=filename, width=width, height=height, **receipt))
    for name in ARRAYS:
        np.save(dest / ('sem_' + name + '.npy'), np.stack([r[name] for r in encoded]))
    shutil.copyfile(stage / 'sem_text_vectors.npy', dest / 'sem_text_vectors.npy')
    cohort = dict(valid_ids=lock['valid_ids'], valid_rows=lock['valid_rows'], changed_ids=changed,
                  lock_sha256=sha(HERE / 'VALID_LOCK.json'), split='VALID1000 only')
    cohort['sha256'] = canonical_sha(cohort)
    save(out / 'cohort.json', cohort); save(out / 'additions.json', additions)
    save(out / 'native_selected1000.json', [native[i] for i in lock['valid_ids']])
    save(out / 'YOLO_selected1000.json', detections)
    save(out / 'input_guard.json', dict(passed=True, images=1000, changed_images=len(changed),
         added_slots=sum(len(r['added']) for r in additions), policy=POLICY, relations_and_old_slots_exact=True,
         native_arrays_match_frozen_cache=True, text_vectors_sha256=source_vectors_sha,
         candidate_arrays_sha256={p.name: sha(p) for p in dest.glob('*.npy')},
         prediction_selection_uses_GT_or_references=False, new_CLIP_encoding=False, total_cap=8))
    cfg.update(augmented_stage=str(dest), cohort_sha256=cohort['sha256'], vocabulary_sha256=VOCAB_SHA)
