"""ID/provenance accounting only; no detector, model or metric scorer."""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = HERE / 'source'
CACHE_SHA = '498825daf8f8773a1c92f4111dc4ccf1f4296343f952b486e0aa56caf82ec04c'


def read(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def ids(path):
    lines = path.read_text(encoding='utf-8').splitlines()
    result = [int(Path(line).stem) for line in lines]
    assert len(result) == len(set(result)), 'Duplicate image ID in ' + str(path)
    return set(result)


def main():
    checks = []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    lock_file = ROOT / 'experiments/beam_scst_epoch2/run1_review_cache/test/test_lock.json'
    input_file = ROOT / 'experiments/beam_scst_epoch2/run1_review_cache/test/rerank/inference_inputs.json'
    old_lock_file = ROOT / 'experiments/clip_patch_baseline/TEST199_LOCK.json'
    lock, inputs, old = read(lock_file), read(input_file), read(old_lock_file)
    test = set(lock['expected_test_ids'])
    check('exact 5000 sorted unique pipeline TEST IDs', len(test) == 5000 and sorted(test) == lock['expected_test_ids'])
    check('historical and final TEST cohort match', old['expected_test_ids'] == lock['expected_test_ids'])
    id_hash = hashlib.sha256(json.dumps(sorted(test), separators=(',', ':')).encode()).hexdigest()
    check('cohort canonical SHA matches sealed lock', id_hash == old['test_id_sha256'])
    check('final inference ID order matches lock', [row['coco_id'] for row in inputs] == sorted(test))
    check('Full v202 export identity', lock['checkpoint_sha256'] == '5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb')
    cache_file = SOURCE / 'objectdetectioncache.download'
    check('actual downloaded detector cache exact pipeline SHA', sha(cache_file) == CACHE_SHA)
    cache = read(cache_file)
    pattern = re.compile(r'COCO_(train2014|val2014)_([0-9]{12})[.]jpg')
    groups = {'train2014': set(), 'val2014': set()}
    row_fields, object_fields = Counter(), Counter()
    names = {}
    for path, record in cache.items():
        name = Path(path).name
        match = pattern.fullmatch(name)
        check_name = match is not None
        if not check_name:
            raise AssertionError('Unexpected metadata/nonimage key: ' + path)
        group, number = match.group(1), int(match.group(2))
        if number in names:
            raise AssertionError('Repeated cache image ID')
        groups[group].add(number)
        names[number] = name
        row_fields.update(record.keys())
        for obj in record['objects']:
            object_fields.update(obj.keys())
    check('full detector cache image coverage', len(cache) == 123287 and len(groups['train2014']) == 82783 and len(groups['val2014']) == 40504)
    check('2014 partitions disjoint', not groups['train2014'] & groups['val2014'])
    check('cache contains no provenance fields', set(row_fields) == {'objects'} and set(object_fields) == {'label', 'bbox', 'conf'})
    check('all TEST IDs are original val2014', test <= groups['val2014'] and not test & groups['train2014'])
    check('inference paths match exact detector source names', all(Path(row['image_path']).name == names[row['coco_id']] for row in inputs))
    train17, val17 = ids(SOURCE / 'train2017.txt'), ids(SOURCE / 'val2017.txt')
    check('published 2017 train/val counts', len(train17) == 118287 and len(val17) == 5000)
    check('2017 train/val disjoint', not train17 & val17)
    check('2017 union equals actual COCO 2014 union', train17 | val17 == groups['train2014'] | groups['val2014'])
    check('2017 validation subset of original val2014', val17 <= groups['val2014'])
    mirror = read(SOURCE / 'instances_val2017.json')
    check('independent annotation mirror agrees on val2017 IDs', {row['id'] for row in mirror['images']} == val17)
    intersections = dict(train2014=sorted(test & groups['train2014']), train2017=sorted(test & train17), val2017=sorted(test & val17))
    check('TEST partition accounting', set(intersections['train2017']) | set(intersections['val2017']) == test)
    provenance = read(HERE / 'DETECTOR_PROVENANCE.json')
    check('detector provenance explicitly distinguishes user report from binary verification', provenance['variant'] == 'YOLOv8m' and provenance['user_finetuned'] is False and provenance['actual_checkpoint_binary_verified'] is False)
    result = dict(status='OVERLAP_VERIFIED_DETECTOR_VARIANT_USER_CONFIRMED_BINARY_UNVERIFIED', date='2026-12-07',
                  detector_cache=dict(dataset='ducanh2403/objectdetectionecache', version=1, bytes=cache_file.stat().st_size,
                                      sha256=CACHE_SHA, images=len(cache), row_fields=dict(row_fields), object_fields=dict(object_fields),
                                      checkpoint_name=provenance['official_checkpoint_name'], checkpoint_sha256=None,
                                      detector_training_dataset='COCO train2017 (official pretrained recipe; user confirmed stock weights)',
                                      checkpoint_provenance_present=False),
                  detector_provenance=provenance,
                  pipeline=dict(weights='ducanh3/notebook7bc83c4c76/202', test_output='ducanh3/notebook7bc83c4c76/202',
                                test_images=5000, test_id_sha256=id_hash, original_image_partition='val2014'),
                  intersection_counts={key: len(value) for key, value in intersections.items()},
                  intersection_percent={key: len(value) / 50 for key, value in intersections.items()},
                  intersection_ids=intersections, checks_passed=len(checks), checks=checks,
                  source_sha256={path.name: sha(path) for path in (cache_file, SOURCE/'train2017.txt', SOURCE/'val2017.txt',
                    SOURCE/'coco2017labels.zip', SOURCE/'instances_val2017.json', SOURCE/'coco.yaml', lock_file, input_file, old_lock_file)},
                  evidence_limits=['YOLOv8m stock pretrained COCO weights confirmed by user; actual checkpoint binary/SHA and producer code are unavailable. Training split attributed from official stock recipe.',
                    'train2014-only excludes original val2014; train2014+valminusminival has the same image pool as train2017.',
                    'Detector exposure to images/box labels differs from caption-decoder training on TEST references.',
                    'Counts alone cannot quantify effect on CIDEr/CHAIR or establish test-caption leakage.',
                    '593 images in val2017 may have been used for detector validation/model selection, not necessarily gradient updates.'],
                  inference_or_training_run=False, manuscript_changed=False)
    # v202 is the training/export source AND the epoch2 run's TEST source, not the detector producer.
    save(HERE / 'RESULT.json', result)
    with (HERE / 'TEST5000_SPLIT_MEMBERSHIP.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['coco_id', 'original_filename', 'in_train2014', 'in_train2017', 'in_val2017'])
        writer.writerows((number, names[number], number in groups['train2014'], number in train17, number in val17) for number in sorted(test))
    print(json.dumps(dict(counts=result['intersection_counts'], checks=len(checks), checkpoint='YOLOv8m user-confirmed stock COCO; binary SHA unavailable')))


if __name__ == '__main__':
    main()
