"""D/DC selection from saved CE candidates; no detector or metric imports."""
import hashlib
import json
import math
from pathlib import Path

POLICIES = ('D', 'DC')
METRICS = ('BLEU_1', 'BLEU_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'CHAIRs', 'CHAIRi')
CHECKPOINT = 'a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'
VERSION = 'ducanh3/notebook7bc83c4c76/179'
FIELDS = {'coco_id', 'candidates', 'clipscore', 'expected_D'}


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    temp.replace(path)


def minmax(values):
    low, high = min(values), max(values)
    return [1.] * len(values) if high == low else [(v - low) / (high - low) for v in values]


def select(row, policy):
    if policy not in POLICIES or set(row) != FIELDS:
        raise ValueError('Only locked D/DC and prediction-only row fields are accepted')
    candidates, clip = row['candidates'], row['clipscore']
    if len(candidates) != 5 or len(clip) != 5:
        raise ValueError('Need five candidates and five CLIP scores')
    if any(set(c) != {'caption', 'logprob'} or not isinstance(c['caption'], str) or not c['caption'].strip()
           or type(c['logprob']) not in (int, float) or not math.isfinite(c['logprob']) for c in candidates):
        raise ValueError('Malformed or nonfinite candidate')
    if any(type(v) not in (int, float) or not math.isfinite(v) for v in clip):
        raise ValueError('Malformed or nonfinite CLIP score')
    d, c = minmax([r['logprob'] for r in candidates]), minmax(clip)
    weight = 0. if policy == 'D' else 4 / 7
    rank = max(range(5), key=lambda i: ((1 - weight) * d[i] + weight * c[i], -i))
    return rank, candidates[rank]['caption']


def validate(snapshot, images=5000):
    if (snapshot['source_version'], snapshot['checkpoint_sha256'], snapshot['seed'], snapshot['SCST_epochs']) != (VERSION, CHECKPOINT, 43, 0):
        raise ValueError('Wrong CE source/seed/stage')
    rows, refs = snapshot['rows'], snapshot['references']
    ids = [r['coco_id'] for r in rows]
    if len(ids) != images or len(set(ids)) != images or ids != sorted(ids) or any(type(i) != int for i in ids):
        raise ValueError('Missing, duplicate or unordered cohort')
    if len(refs) != images or {r['coco_id'] for r in refs} != set(ids):
        raise ValueError('Reference cohort mismatch')
    if any(len(r['references']) < 5 or any(not isinstance(t, str) or not t.strip() for t in r['references']) for r in refs):
        raise ValueError('Invalid references')
    for row in rows:
        rank, caption = select(row, 'D')
        if rank != 0 or caption != row['expected_D']:
            raise ValueError('Historical CE top1 replay differs')
        select(row, 'DC')
    metric = snapshot['historical_metrics']['D']
    if not set(METRICS) <= set(metric) or any(not math.isfinite(metric[k]) for k in METRICS):
        raise ValueError('Missing historical CE metrics')
    return True


def prepare(source, out):
    snapshot = read(source)
    validate(snapshot)
    out = Path(out)
    for policy in POLICIES:
        selected = []
        for row in snapshot['rows']:
            rank, caption = select(row, policy)
            selected.append(dict(coco_id=row['coco_id'], caption=caption, selected_rank=rank))
        save(out / (policy + '_captions.json'), selected)
    save(out / 'references.json', snapshot['references'])
    names = ['references.json'] + [p + '_captions.json' for p in POLICIES]
    seal = dict(source_version=VERSION, checkpoint_sha256=CHECKPOINT, snapshot_sha256=sha(source), images=5000,
                candidates=25000, files_sha256={n: sha(out / n) for n in names}, training=False,
                caption_inference=False, CLIP_inference=False, detector_used_in_selector=False,
                detector_still_used_upstream_M3=True, test_tuning=False, prior_TEST_exposure=True)
    save(out / 'selection_receipt.json', seal)
    print('CE D top1 exact replay PASS; D/DC selected without detector or references.', flush=True)


def verify_selection(out, source):
    out = Path(out)
    receipt = read(out / 'selection_receipt.json')
    if (receipt['snapshot_sha256'], receipt['images'], receipt['source_version'], receipt['checkpoint_sha256']) != (sha(source), 5000, VERSION, CHECKPOINT):
        raise ValueError('Changed selection source')
    for name, digest in receipt['files_sha256'].items():
        if sha(out / name) != digest:
            raise ValueError('Changed captions/references ' + name)
    return receipt
