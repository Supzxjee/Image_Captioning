"""Metadata-only replay of user-run coverage ZIP cache. Never imports Torch/model/scorer."""
from collections import Counter
import csv
import hashlib
import io
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.extend([str(HERE.parent / 'prompt_region_train_audit'), str(HERE.parent / 'csa_paper'), str(ROOT)])
from audit_data import canon, iou, DATA_SHA
from coco_annotations import ARCHIVE_SHA, MEMBERS
from coverage_data import canonical_sha, image_coverage, summarize, noun_lexicon, UPT_SHA, YOLO_SHA


def independent_match_count(gt, predictions):
    """Reverse-side augmenting paths, independent of saved GT->prediction assignments."""
    edges = [[i for i, g in enumerate(gt) if canon(p['label']) == g['label'] and iou(p['bbox'], g['bbox']) >= .5]
             for p in predictions]
    gt_owner = {}

    def visit(prediction, seen):
        for target in edges[prediction]:
            if target in seen:
                continue
            seen.add(target)
            if target not in gt_owner or visit(gt_owner[target], seen):
                gt_owner[target] = prediction
                return True
        return False

    for p in range(len(predictions)):
        visit(p, set())
    return len(gt_owner)


def run():
    cache = json.loads((ROOT / 'tmp/review_cache/native_prompt_object_coverage_v1/archive_text.json').read_text(encoding='utf-8'))
    texts = cache['texts']
    inventory = {r['name']: r for r in cache['inventory']}
    checks = []

    def check(value, description):
        if not value:
            raise AssertionError(description)
        checks.append(description)

    def read(name):
        return json.loads(texts[name])

    check(len(inventory) == len(cache['inventory']) == 31, '31 unique archive members')
    for name, value in texts.items():
        check(hashlib.sha256(value.encode()).hexdigest() == inventory[name]['sha256'], 'cached member seal: ' + name)
    expected = json.loads((HERE / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['source_sha256']
    check(read('notebook_source_receipt.json') == expected, '15 packaged source receipt identities')
    for name, expected_sha in expected.items():
        check(inventory['source/' + name]['sha256'] == expected_sha, 'archived source SHA: ' + name)
    for name in ('coverage_data.py', 'run_coverage.py', 'COHORT_LOCK.json', 'PROTOCOL.md'):
        check(hashlib.sha256((HERE / name).read_text(encoding='utf-8').encode()).hexdigest() == expected[name], 'trusted local source: ' + name)
    lock = json.loads((HERE / 'COHORT_LOCK.json').read_text(encoding='utf-8'))
    native = read('native_records.json')
    check(canonical_sha(native) == lock['native_records_canonical_sha256'], 'exact native records from earlier audit')
    check([r['coco_id'] for r in native] == lock['ids'] == read('cohort.json')['ids'], 'same200 selected ID order')
    check(len(native) == len(set(lock['ids'])) == 200 and all(r['group'] == 'train' for r in native), '200 unique supplied TRAIN records')
    source = read('source_receipt.json')
    check(source['cohort'] == lock, 'cohort seal in runtime receipt')
    check(source['native']['Karpathy_sha256'] == DATA_SHA, 'Karpathy whole-source SHA reported')
    check(source['cached_UPT']['sha256'] == UPT_SHA and source['YOLO']['sha256'] == YOLO_SHA, 'UPT/YOLO whole-source SHA reported')
    check(source['annotations']['archive_sha256'] == ARCHIVE_SHA, 'official annotation archive SHA reported')
    check(source['annotations']['members'] == {f'annotations/instances_{split}2014.json': sha for split, sha in MEMBERS.items()}, 'official annotation member SHAs reported')
    check(source['native_replay_images'] == 200 and source['numeric_replay_atol'] == 1e-6, 'native replay contract retained')
    annotations = read('filtered_annotations.json')
    previous = json.loads((ROOT / 'tmp/review_cache/native_prompt_region_train_audit_v1/archive_text.json').read_text(encoding='utf-8'))['texts']
    old_annotations = json.loads(previous['filtered_annotations.json'])
    check(annotations['images'] == old_annotations['images'] and annotations['categories'] == old_annotations['categories'], 'same prior GT image/category metadata')
    check(all(annotations['annotations'].get(str(i), []) == old_annotations['annotations'].get(str(i), []) for i in lock['ids']), 'same prior filtered GT annotations')
    upt = read('upt_selected200.json')
    yolo = read('yolo_selected200.json')
    records = read('records.json')
    check(len(records) == 200 and [r['coco_id'] for r in records] == lock['ids'], '200 output records/order')
    check(set(upt) == set(yolo) == {r['filename'] for r in native}, 'UPT/YOLO filtered filename sets')
    for row, saved in zip(native, records):
        identity = str(row['coco_id'])
        refs = [dict(raw=r['raw'], tokens=r['tokens']) for r in saved['caption_reference_diagnostics']]
        recomputed = image_coverage(row, upt[row['filename']], yolo[row['filename']], annotations['images'][identity],
                    annotations['annotations'].get(identity, []), refs, annotations['categories'])
        check(recomputed == saved, 'full record/join/trace/caption-lexicon replay: ' + identity)
        for stage, predictions in saved['stages'].items():
            indices = [g['matched_prediction_index'][stage] for g in saved['gt_instances'] if g['matched_prediction_index'][stage] is not None]
            check(len(indices) == len(set(indices)), 'one-to-one prediction assignment: ' + identity + '/' + stage)
            for g in saved['gt_instances']:
                index = g['matched_prediction_index'][stage]
                if index is not None:
                    p = predictions[index]
                    check(canon(p['label']) == g['label'] and iou(p['bbox'], g['bbox']) >= .5, 'assigned edge geometry: ' + identity + '/' + stage + '/' + str(g['id']))
            check(len(indices) == independent_match_count(saved['gt_instances'], predictions), 'independent maximum match count: ' + identity + '/' + stage)
    summary, missing = summarize(records)
    saved = read('summary.json')
    check(all(saved[k] == v for k, v in summary.items()), 'all summary/per-class/size/trace/missing totals replay')
    check(missing == read('missing_caption_GT_classes.json'), 'all40 missing caption+GT class pairs replay')
    check(noun_lexicon(annotations['categories']) == read('lexicon.json'), 'exact diagnostic lexicon')
    table = list(csv.DictReader(io.StringIO(texts['coverage_table.csv'])))
    for row in table:
        stage = saved['stages'][row['stage']]
        check(int(row['class_present']) == stage['class_present'] and int(row['caption_GT_class_present']) == stage['caption_GT_class_present']
              and int(row['one_to_one_matched_instances']) == stage['matched_GT_instances'], 'CSV numbers: ' + row['stage'])
    check(read('run_status.json')['complete'] and read('phase.json')['complete'] and saved['status'] == 'OBJECT_PROMPT_COVERAGE_COMPLETE', 'complete CPU run')
    check(not any(saved[k] for k in ('model_executed', 'training', 'test_or_valid_used', 'scorer_executed', 'new_prompts_created')), 'no model/training/scorer/VALID/TEST/new prompts')
    decomposition = dict(missing_pairs=len(missing), images=len({r['coco_id'] for r in missing}),
        absent_from_cached_UPT=sum(not r['class_present']['cached_UPT'] for r in missing),
        lost_after_cached_UPT=sum(r['class_present']['cached_UPT'] for r in missing),
        YOLO_GT_supported_pairs=sum(r['YOLO_annotation_supported'] for r in missing),
        YOLO_GT_supported_images=len({r['coco_id'] for r in missing if r['YOLO_annotation_supported']}),
        absent_UPT_but_YOLO_GT_supported=sum(not r['class_present']['cached_UPT'] and r['YOLO_annotation_supported'] for r in missing),
        lost_after_UPT_details=[])
    lookup = {r['coco_id']: r for r in records}
    for row in missing:
        if row['class_present']['cached_UPT']:
            reasons = Counter(t['reason'] for t in lookup[row['coco_id']]['trace'] if canon(t['label']) == row['label'])
            decomposition['lost_after_UPT_details'].append(dict(coco_id=row['coco_id'], label=row['label'], source_object_reasons=dict(reasons)))
    check((decomposition['absent_from_cached_UPT'], decomposition['lost_after_cached_UPT'], decomposition['YOLO_GT_supported_pairs']) == (33, 7, 31), '33 absent +7 join losses;31 supported opportunities')
    rates = {stage: dict(all_GT_class_presence_percent=100 * r['class_present'] / r['image_class_pairs'],
              caption_GT_class_presence_percent=100 * r['caption_GT_class_present'] / r['caption_GT_image_class_pairs'],
              all_GT_instance_match_percent=100 * r['matched_GT_instances'] / r['noncrowd_valid_GT_instances']) for stage, r in saved['stages'].items()}
    result = dict(status='CPU_COVERAGE_AUDITED_COMPLETE', date='2026-11-30', output_version=None, output_notebook=None,
        zip_sha256=cache['zip_sha256'], source_files=15, archive_members=31, summary=saved, rates_percent=rates,
        caption_missing_decomposition=decomposition, checks_passed=len(checks), checks=checks,
        limits=['Full native/UPT/YOLO/Karpathy/annotation file identities are runtime receipts; selected subsets, prior native cohort/GT and all calculations independently replayed here.',
                'References are re-extracted from supplied diagnostic records; full dataset captions were not independently loaded locally.',
                'Dictionary class mentions do not resolve instances or define obligatory caption content.200 random TRAIN images, not an independent caption benchmark.',
                'No images in this ZIP; YOLO opportunity means annotation support, not new visual confirmation or caption improvement.',
                'No local Torch/model/scorer/Kaggle execution or new augmentation/training.'],
        recommendation='Prioritize a bounded, GT/reference-free YOLO object supplementation comparison before changing M3; preserve UPT relations. Proposal only; user must choose the next model experiment.')
    (HERE / 'RUN1_RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    (HERE / 'RUN1_ZIP_MANIFEST.json').write_text(json.dumps(dict(zip_sha256=cache['zip_sha256'], files=cache['inventory']), indent=2) + '\n', encoding='utf-8')
    (HERE / 'RUN1_MISSING_CLASSES.json').write_text(json.dumps(missing, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(dict(checks_passed=len(checks), rates=rates, missing=decomposition), ensure_ascii=True))


if __name__ == '__main__':
    run()
