"""CPU box/category accounting; no model, feature extraction or scorer."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from audit_data import canon, box, iou
from prompt_adapter_data import join_entry
from grounding_labels import lexicon, mentions

UPT_SHA = '24e7861a4aa0e7e731d67689dce195688096232bcbef1b4264034cf520d6957d'
YOLO_SHA = '498825daf8f8773a1c92f4111dc4ccf1f4296343f952b486e0aa56caf82ec04c'


def canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def selected_mapping(path, filenames, expected):
    """Hash full source, stream only selected rows; no latest/fallback inputs."""
    import ijson
    from audit_data import sha
    if sha(path) != expected:
        raise ValueError('Changed source bytes: ' + str(path))
    with Path(path).open('rb') as stream:
        first_key = next(value for _, event, value in ijson.parse(stream) if event == 'map_key')
    prefix = 'data' if first_key == 'data' else ''
    # Detector wrappers may include metadata before `data`; inspect top-level keys without loading values.
    if not prefix and first_key not in filenames and not str(first_key).lower().endswith('.jpg'):
        with Path(path).open('rb') as stream:
            if any(pre == '' and ev == 'map_key' and value == 'data'
                   for pre, ev, value in ijson.parse(stream)):
                prefix = 'data'
    result = {}
    with Path(path).open('rb') as stream:
        for name, row in ijson.kvitems(stream, prefix, use_float=True):
            name = str(name).replace('\\', '/').rsplit('/', 1)[-1]
            if name not in filenames:
                continue
            if name in result:
                raise ValueError('Repeated selected filename: ' + name)
            result[name] = row
    if set(result) != set(filenames):
        raise ValueError('Missing selected source rows: ' + str(sorted(set(filenames) - set(result))))
    return result


def yolo_regions(record, width, height):
    objects = record if isinstance(record, list) else record['objects']
    ordered = sorted(enumerate(objects), key=lambda item: (-float(item[1]['conf']), item[0]))[:150]
    result = []
    for rank, (original_index, obj) in enumerate(ordered):
        confidence = float(obj['conf'])
        if not math.isfinite(confidence) or not 0 <= confidence <= 1:
            raise ValueError('Invalid YOLO confidence')
        pixel = np.clip(np.asarray(obj['bbox'], np.float32), [0, 0, 0, 0],
                        [width, height, width, height]).astype(np.float32)
        normalized = box(pixel / [width, height, width, height])
        result.append(dict(roi=rank, source_index=original_index, label=canon(obj['label']),
                           confidence=confidence, bbox=normalized))
    return result


def same_tree(a, b):
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same_tree(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(same_tree(x, y) for x, y in zip(a, b))
    if type(a) in (int, float) and type(b) in (int, float):
        return math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, abs_tol=1e-6, rel_tol=0)
    return type(a) == type(b) and a == b


def replay(entry, regions, native):
    # Trusted original join receives original label spellings, not evaluation aliases.
    joined = join_entry(entry, regions)
    for field in ('source_mode', 'objects', 'relations', 'counts'):
        if not same_tree(joined[field], native[field]):
            raise ValueError(f'Native175 replay mismatch {native["coco_id"]}: {field}')
    if native['roi_count'] != (len(regions) or 1):
        raise ValueError('Native ROI count differs from reconstructed top150/fallback')
    for obj in native['objects']:
        region = regions[obj['roi']]
        if canon(region['label']) != canon(obj['label']) or not np.allclose(region['bbox'], obj['roi_bbox'], atol=1e-6, rtol=0):
            raise ValueError('Native pooled ROI identity changed')

    mapped = {}
    reasons = {}
    for obj in entry['objects']:
        candidates = [r for r in regions if r['label'] == obj['label']]
        scores = [iou(obj['bbox'], r['bbox']) for r in candidates]
        index = obj['index']
        if not scores:
            reasons[index] = 'no_same_class_YOLO'
        elif max(scores) < .5:
            reasons[index] = 'class_match_but_IoU_below_0.5'
        else:
            best = [j for j, value in enumerate(scores) if math.isclose(value, max(scores), abs_tol=1e-8, rel_tol=0)]
            if len(best) != 1:
                reasons[index] = 'ambiguous_maximum_IoU'
            else:
                mapped[index] = candidates[best[0]]['roi']
    collisions = Counter(mapped.values())
    kept = {o['instance_id'] for o in joined['objects']}
    trace = []
    for obj in entry['objects']:
        index = obj['index']
        reason = reasons.get(index)
        if reason is None:
            reason = ('ROI_collision' if collisions[mapped[index]] > 1 else
                      'kept' if obj['instance_id'] in kept else 'object_slot_cap')
        trace.append(dict(upt_index=index, instance_id=obj['instance_id'], label=obj['label'],
                          reason=reason, candidate_roi=mapped.get(index)))
    return trace


def noun_lexicon(categories):
    lookup = lexicon(categories)
    names = {r['name']: r['id'] for r in categories}
    for name, forms in {'bicycle': ('bike', 'bikes'), 'motorcycle': ('motorbike', 'motorbikes'),
                        'couch': ('sofa', 'sofas'), 'tv': ('television', 'televisions')}.items():
        if name in names:
            lookup.update({form: names[name] for form in forms})
    return lookup


def gt_instances(annotations, names, width, height):
    result = []
    excluded = Counter()
    for annotation in annotations:
        if annotation['iscrowd']:
            excluded['crowd'] += 1
            continue
        x, y, w, h = map(float, annotation['bbox'])
        if not all(math.isfinite(v) for v in (x, y, w, h)) or w <= 0 or h <= 0:
            excluded['invalid_bbox'] += 1
            continue
        try:
            normalized = box([max(0, x / width), max(0, y / height),
                              min(1, (x + w) / width), min(1, (y + h) / height)])
        except ValueError:
            excluded['invalid_clipped_bbox'] += 1
            continue
        area = w * h
        size = 'bbox_area_lt_32sq' if area < 32**2 else 'bbox_area_32sq_to_96sq' if area < 96**2 else 'bbox_area_ge_96sq'
        result.append(dict(id=annotation['id'], label=canon(names[annotation['category_id']]),
                           bbox=normalized, bbox_pixel_area=area, size_bin=size))
    if len({r['id'] for r in result}) != len(result):
        raise ValueError('Repeated GT annotation')
    return sorted(result, key=lambda r: r['id']), dict(excluded)


def instance_matches(gt, predictions):
    """Maximum cardinality same-class IoU matching; one prediction per GT."""
    edges = [[j for _, j in sorted(((-iou(g['bbox'], p['bbox']), j) for j, p in enumerate(predictions)
               if canon(g['label']) == canon(p['label']) and iou(g['bbox'], p['bbox']) >= .5))] for g in gt]
    owners = {}

    def assign(i, visited):
        for j in edges[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owners or assign(owners[j], visited):
                owners[j] = i
                return True
        return False

    for i in range(len(gt)):
        assign(i, set())
    return {gt[i]['id']: j for j, i in owners.items()}


def image_coverage(native, upt, detected, image, annotations, references, categories):
    width, height = image['width'], image['height']
    regions = yolo_regions(detected, width, height)
    # Original source labels must be untouched for reconstruction.
    for region in regions:
        raw = detected if isinstance(detected, list) else detected['objects']
        region['label'] = ' '.join(raw[region['source_index']]['label'].lower().replace('_', ' ').split())
    trace = replay(upt, regions, native)
    gt, excluded = gt_instances(annotations, {r['id']: r['name'] for r in categories}, width, height)
    stages = {'cached_UPT': [dict(label=o['label'], bbox=box(o['bbox'])) for o in upt['objects']],
              'YOLO_top150': regions,
              'native_M3_ROI': [dict(label=o['label'], bbox=box(o['roi_bbox'])) for o in native['objects']]}
    matches = {stage: instance_matches(gt, predictions) for stage, predictions in stages.items()}
    lookup = noun_lexicon(categories)
    names = {r['id']: canon(r['name']) for r in categories}
    reference_rows = [dict(raw=s['raw'], tokens=s['tokens'], mentions=list(mentions(s['tokens'], lookup))) for s in references]
    caption_classes = {names[m['category_id']] for s in reference_rows for m in s['mentions']}
    present = {stage: {canon(p['label']) for p in predictions} for stage, predictions in stages.items()}
    class_rows = []
    for label in sorted({g['label'] for g in gt}):
        members = [g for g in gt if g['label'] == label]
        class_rows.append(dict(label=label, gt_instances=len(members), caption_mentioned=label in caption_classes,
            class_present={stage: label in labels for stage, labels in present.items()},
            matched_gt_instances={stage: sum(g['id'] in found for g in members) for stage, found in matches.items()}))
    for g in gt:
        g['matched_prediction_index'] = {stage: found.get(g['id']) for stage, found in matches.items()}
    return dict(coco_id=native['coco_id'], filename=native['filename'], classes=class_rows, gt_instances=gt,
                excluded_gt=excluded, trace=trace, stages=stages, caption_reference_diagnostics=reference_rows,
                caption_classes_without_valid_noncrowd_GT=sorted(caption_classes - {g['label'] for g in gt}),
                saturation=dict(native_slots=len(native['objects']), cap8_reached=len(native['objects']) == 8,
                                selected_UPT_objects=len(upt['objects']), YOLO_top150=len(regions)))


def summarize(rows):
    totals = {}
    for stage in ('cached_UPT', 'YOLO_top150', 'native_M3_ROI'):
        classes = [c for r in rows for c in r['classes']]
        salient = [c for c in classes if c['caption_mentioned']]
        gt = [g for r in rows for g in r['gt_instances']]
        totals[stage] = dict(image_class_pairs=len(classes), class_present=sum(c['class_present'][stage] for c in classes),
            caption_GT_image_class_pairs=len(salient), caption_GT_class_present=sum(c['class_present'][stage] for c in salient),
            noncrowd_valid_GT_instances=len(gt), matched_GT_instances=sum(g['matched_prediction_index'][stage] is not None for g in gt),
            instance_by_bbox_size={size: dict(total=sum(g['size_bin'] == size for g in gt),
                matched=sum(g['size_bin'] == size and g['matched_prediction_index'][stage] is not None for g in gt))
                for size in sorted({g['size_bin'] for g in gt})})
    missing = [dict(coco_id=r['coco_id'], filename=r['filename'], **c,
                    YOLO_annotation_supported=c['matched_gt_instances']['YOLO_top150'] > 0)
               for r in rows for c in r['classes'] if c['caption_mentioned'] and not c['class_present']['native_M3_ROI']]
    per_class = {}
    for label in sorted({c['label'] for r in rows for c in r['classes']}):
        selected = [c for r in rows for c in r['classes'] if c['label'] == label]
        per_class[label] = dict(image_class_pairs=len(selected), GT_instances=sum(c['gt_instances'] for c in selected),
            caption_GT_image_class_pairs=sum(c['caption_mentioned'] for c in selected),
            present={stage: sum(c['class_present'][stage] for c in selected) for stage in totals},
            matched_GT_instances={stage: sum(c['matched_gt_instances'][stage] for c in selected) for stage in totals})
    return dict(images=len(rows), stages=totals, per_class=per_class,
                selected_UPT_trace_counts=dict(Counter(t['reason'] for r in rows for t in r['trace'])),
                GT_exclusions=dict(sum((Counter(r['excluded_gt']) for r in rows), Counter())),
                images_at_native_cap8=sum(r['saturation']['cap8_reached'] for r in rows),
                missing_caption_GT_class_pairs=len(missing),
                missing_with_YOLO_annotation_support=sum(c['YOLO_annotation_supported'] for c in missing)), missing
