"""User-run CPU audit of the approved fixed200; no model or new prompts."""
import argparse
import csv
import io
import time
from pathlib import Path
from audit_data import read, save, sha, load_native
from coco_annotations import annotations_for
from coverage_data import UPT_SHA, YOLO_SHA, canonical_sha, selected_mapping, image_coverage, summarize


def run(cfg):
    import ijson
    out = Path(cfg['output'])
    start = time.monotonic()
    deadline = start + cfg['wall_seconds']
    save(out / 'phase.json', dict(phase='native_fixed200', complete=False))
    native, karpathy, source = load_native(cfg)
    lock = read(Path(__file__).with_name('COHORT_LOCK.json'))
    if [r['coco_id'] for r in native] != lock['ids'] or canonical_sha(native) != lock['native_records_canonical_sha256']:
        raise ValueError('Different200 or native records from approved audit')
    save(out / 'native_records.json', native)
    save(out / 'cohort.json', dict(ids=lock['ids'], seed=lock['seed'], split='TRAIN/restval only'))
    filenames = {r['filename'] for r in native}
    sources = {}
    for name, path, expected in [('UPT', cfg['upt_cache'], UPT_SHA), ('YOLO', cfg['detections'], YOLO_SHA)]:
        print('Hashing/streaming exact cached', name, 'metadata; no inference.', flush=True)
        if time.monotonic() >= deadline:
            raise TimeoutError('CPU audit deadline')
        sources[name] = selected_mapping(path, filenames, expected)
        save(out / (name.lower() + '_selected200.json'), sources[name])
    refs = {}
    with Path(cfg['dataset_json']).open('rb') as stream:
        for row in ijson.items(stream, 'images.item', use_float=True):
            identity = int(row['cocoid'])
            if identity not in karpathy:
                continue
            if identity in refs or row['split'] not in ('train', 'restval') or row['filename'] != karpathy[identity]['filename']:
                raise ValueError('Foreign/repeated reference row')
            refs[identity] = row['sentences']
    if set(refs) != set(karpathy):
        raise ValueError('Missing TRAIN reference captions')
    images, annotations, categories, annotation_source = annotations_for(set(refs), cfg, deadline)
    save(out / 'filtered_annotations.json', dict(images=images, annotations=dict(annotations), categories=categories))
    records = []
    for i, row in enumerate(native, 1):
        if time.monotonic() >= deadline:
            raise TimeoutError('CPU coverage deadline')
        identity = row['coco_id']
        records.append(image_coverage(row, sources['UPT'][row['filename']], sources['YOLO'][row['filename']],
                       images[identity], annotations[identity], refs[identity], categories))
        if i % 25 == 0:
            print('Coverage metadata', i, '/200; no model.', flush=True)
    summary, missing = summarize(records)
    summary.update(status='OBJECT_PROMPT_COVERAGE_COMPLETE', seconds=time.monotonic() - start,
                   model_executed=False, training=False, test_or_valid_used=False, scorer_executed=False,
                   source_UPT_is_already_selected=True, new_prompts_created=False,
                   limitations=['Names in TRAIN captions are dictionary-matched diagnostic cues, not obligatory caption content or resolved instance references.',
                                'Unmatched GT is not a false prompt. Whole detector raw output before cached UPT selection is unavailable.',
                                'Maximum one-to-one same-class IoU>=0.5 matches are annotation support, not visual truth.',
                                'GT size bins use bbox width*height, not segmentation area or official COCO AP size evaluation.',
                                'Coverage and YOLO opportunity do not establish decoder use, caption gains or safe prompt augmentation.'])
    save(out / 'records.json', records)
    save(out / 'missing_caption_GT_classes.json', missing)
    save(out / 'summary.json', summary)
    from coverage_data import noun_lexicon
    save(out / 'lexicon.json', noun_lexicon(categories))
    save(out / 'source_receipt.json', dict(native=source, annotations=annotation_source, cohort=lock,
         cached_UPT=dict(path=cfg['upt_cache'], sha256=UPT_SHA), YOLO=dict(path=cfg['detections'], sha256=YOLO_SHA),
         native_replay_images=200, numeric_replay_atol=1e-6, reference_use='diagnostic-only; not input/matching/prompt generation'))
    with (out / 'coverage_table.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['stage', 'all_GT_image_class_pairs', 'class_present', 'caption_GT_image_class_pairs',
                         'caption_GT_class_present', 'all_GT_instances', 'one_to_one_matched_instances'])
        for stage, r in summary['stages'].items():
            writer.writerow([stage, r['image_class_pairs'], r['class_present'], r['caption_GT_image_class_pairs'],
                             r['caption_GT_class_present'], r['noncrowd_valid_GT_instances'], r['matched_GT_instances']])
    save(out / 'phase.json', dict(phase='complete', complete=True))
    print('CPU object coverage complete:', {k: v for k, v in summary.items() if k not in ('per_class', 'limitations')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('config')
    run(read(parser.parse_args().config))
