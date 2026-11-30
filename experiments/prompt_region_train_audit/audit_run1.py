"""Replay geometry and provenance from the once-read ZIP cache; no model/scorer."""
import base64
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
from PIL import Image
from audit_data import measurements, review_selection, DATA_SHA, key
from coco_annotations import ARCHIVE_SHA, MEMBERS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = ROOT / 'tmp/review_cache/native_prompt_region_train_audit_v1'


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def run():
    cached = json.loads((CACHE / 'archive_text.json').read_text(encoding='utf-8'))
    texts = cached['texts']
    inventory = {r['name']: r for r in cached['inventory']}
    checks = []

    def check(value, description):
        if not value:
            raise AssertionError(description)
        checks.append(description)

    def read(name):
        return json.loads(texts[name])

    check(len(inventory) == len(cached['inventory']) == 83, 'unique 83 archive members')
    for name, value in texts.items():
        check(digest(value.encode('utf-8')) == inventory[name]['sha256'], 'cached text hash: ' + name)
    manifest = json.loads((HERE / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['source_sha256']
    check(read('notebook_source_receipt.json') == manifest, 'six source receipt locks')
    for name, expected in manifest.items():
        check(inventory['source/' + name]['sha256'] == expected, 'archived source: ' + name)
        check(digest((HERE / name).read_bytes().replace(b'\r\n', b'\n')) == expected,
              'trusted local source (LF text): ' + name)

    source = read('source_receipt.json')
    lock = json.loads((HERE / 'PROMPT175_LOCK.json').read_text(encoding='utf-8'))
    check(source['prompt']['files_sha256'] == lock['files'], 'native v175 file locks reported')
    check(source['prompt']['receipt_sha256'] == lock['cache_receipt_sha256'], 'native receipt lock reported')
    check(source['prompt']['Karpathy_sha256'] == DATA_SHA, 'Karpathy source lock reported')
    check(source['annotations']['archive_sha256'] == ARCHIVE_SHA, 'official annotation archive lock reported')
    check(source['annotations']['members'] == {f'annotations/instances_{s}2014.json': h for s, h in MEMBERS.items()},
          'official annotation member locks reported')
    cohort = read('cohort.json')
    native = read('native_records.json')
    ids = [r['coco_id'] for r in native]
    check(ids == cohort['ids'] == source['prompt']['selected_train_ids'], 'selected ID order preserved')
    check(len(ids) == len(set(ids)) == 200, '200 unique images')
    check(ids == sorted(ids, key=lambda i: key('image/' + str(i))), 'deterministic selected-ID order')
    check(cohort['source_split_counts'] == {'restval': 42, 'train': 158}, 'reported TRAIN/restval counts')
    check(all(r['group'] == 'train' for r in native), 'all supplied native rows TRAIN')
    annotations = read('filtered_annotations.json')
    images = {int(k): v for k, v in annotations['images'].items()}
    gt = {int(k): v for k, v in annotations['annotations'].items()}
    check(set(images) == set(ids) and set(gt) <= set(ids), 'filtered annotations belong to selected IDs')
    check(all(not r['objects'] for r in native if r['coco_id'] not in gt),
          'images with omitted empty annotation lists have no slots to score')
    gt = {i: gt.get(i, []) for i in ids}
    objects, relations = measurements(native, images, gt, annotations['categories'])
    check(objects == read('objects.json'), 'all object geometry/GT/class/instance records replay exactly')
    check(relations == read('relations.json'), 'all relation endpoints/ROI identities replay exactly')
    summary = read('summary.json')
    counts = dict(Counter(r['annotation_status'] for r in objects))
    check(counts == summary['object_annotation_support'] == {
        'both_supported': 546, 'UPT_only_supported': 6, 'unconfirmed_both': 39, 'ROI_only_supported': 7},
        '598 annotation support counts')
    check(len(objects) == summary['native_object_slots'] == 598, '598 object slots')
    check(len(relations) == summary['native_relation_slots'] == 101, '101 relation slots')
    check(sum(not r['objects'] for r in native) == summary['images_without_objects'] == 8, '8 images without objects')
    check(sum(not r['relations'] for r in native) == summary['images_without_relations'] == 147, '147 without relations')
    check(sum(r['different_unique_GT_instances'] for r in objects) == 1 == summary['possible_unique_instance_difference'],
          'one possible unique instance difference, not a confirmed visual error')
    cases = review_selection(objects, relations)
    check(cases == read('review_cases.json'), 'stratified 70-case selection/order replay')
    cohort_sha = digest('\n'.join(r['case_id'] for r in cases).encode())
    check(cohort_sha == summary['review_cohort_sha256'] == source['review_cohort_sha256'], 'review cohort ID seal')
    receipts = read('image_receipt.json')
    check(len(receipts) == 61 and all(r['ok'] for r in receipts.values()), '61 review images available')
    for identity, receipt in receipts.items():
        raw = (CACHE / receipt['thumbnail']).read_bytes()
        check(digest(raw) == receipt['thumbnail_sha256'] == inventory[receipt['thumbnail']]['sha256'],
              'thumbnail SHA: ' + identity)
        image = Image.open(io.BytesIO(raw))
        meta = images[int(identity)]
        check((receipt['official_width'], receipt['official_height']) == (meta['width'], meta['height'])
              and image.size == (meta['width'], meta['height']), 'thumbnail/annotation dimensions: ' + identity)
    html = texts['review.html']
    rows, _ = json.JSONDecoder().raw_decode(html.split('const rows=', 1)[1])
    check(len(rows) == len(cases) == 70, '70 embedded HTML cases')
    for row, case in zip(rows, cases):
        row = dict(row)
        encoded = row.pop('image_data')
        check(row == case, 'embedded record identity: ' + case['case_id'])
        check(digest(base64.b64decode(encoded.split(',', 1)[1])) == receipts[str(case['coco_id'])]['thumbnail_sha256'],
              'embedded image identity: ' + case['case_id'])
    template = read('review_labels_template.json')
    check(all(not r['label'] and not r['notes'] for r in template['labels']), 'original labels unscored')
    check(all(r['human_label'] is None for r in objects + relations), 'no fabricated human labels in original run')
    check(read('run_status.json')['complete'] and read('phase.json')['complete'], 'CPU job complete')
    check(not any(summary[k] for k in ('training', 'model_executed', 'metric_scorer_executed',
          'test_or_valid_cases_used', 'human_labels_created', 'automatic_negative_labels_created')), 'read-only TRAIN audit scope')
    draft = json.loads((HERE / 'VISUAL_DRAFT_LABELS.json').read_text(encoding='utf-8'))
    check(draft['cohort_sha256'] == cohort_sha and draft['review_status'] == 'assistant_draft_requires_user_confirmation',
          'draft provenance retained')
    check([r['case_id'] for r in draft['labels']] == [r['case_id'] for r in cases], 'draft 70 IDs in correct order')
    draft_counts = {kind: dict(Counter(r['label'] for r in draft['labels'] if r['kind'] == kind))
                    for kind in ('object', 'relation')}
    check(draft_counts == draft['counts'] == {'object': {'correct': 42, 'ambiguous': 5, 'wrong_label': 3},
          'relation': {'correct': 16, 'ambiguous': 4}}, 'assistant draft counts, not gold accuracy')
    result = dict(status='CPU_AUDIT_COMPLETE_VISUAL_DRAFT_PENDING_USER', date='2026-11-30',
        output_version=None, output_notebook=None, zip_sha256=cached['zip_sha256'],
        archive_files=len(inventory), source_files=len(manifest), summary=summary,
        visual_draft=dict(counts=draft_counts, annotation_assisted=True, human_confirmed=False,
                          cases=70, contact_sheets=18, enlarged_closeups_actually_viewed=12),
        checks=dict(passed=len(checks), descriptions=checks),
        limitations=['Full original native/COCO annotation files are not in review ZIP; whole-source SHA and TRAIN membership are runtime receipts, not independently rehashed here.',
                     'Image original-source SHA is a receipt; supplied JPEG thumbnail bytes and embedded HTML images were independently checked.',
                     'Review is stratified/enriched, annotation-assisted and assistant-only; no population error rate or relation accuracy claim.',
                     'No local model, Torch, scorer or Kaggle execution. No causal caption improvement evidence.'],
        recommendation='Do not create automatic negative labels from missing GT overlap or launch a compatibility-filter train. Confirm uncertain visual labels before a new method decision.')
    (HERE / 'RUN1_RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (HERE / 'RUN1_ZIP_MANIFEST.json').write_text(json.dumps(dict(zip_sha256=cached['zip_sha256'], files=cached['inventory']), indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(passed=len(checks), annotation_counts=counts, visual_draft=draft_counts)))


if __name__ == '__main__':
    run()
