"""Pure standard-library contracts; never imports a model or metric scorer."""
from collections import Counter
import hashlib
import json
import math
from pathlib import Path

SEED = 20261206
N = 5000
VERSION = 'ducanh3/notebook7bc83c4c76/202'
WEIGHT_SHA = '5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
DATA_SHA = '2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d'
VOCAB_SHA = 'cc5f48afa9e471c7a8fd9e30ac58df2e47a54fbf4c0e86b6e0e340006b1601fd'
RULE = dict(cider_delta_raw=.10, length_gap_fraction=.30, minimum_pair_images=500,
            manual_images=200, minimum_manual_match=.90, maximum_manual_reverse=.05)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                      ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b''): h.update(chunk)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n'
    temporary = p.with_name(p.name + '.tmp'); temporary.write_text(raw, encoding='utf-8')
    temporary.replace(p)


def jsonl(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip(): yield json.loads(line)


def choose_ids(ids, size=N):
    if len(set(ids)) != len(ids) or any(type(i) is not int or i < 0 for i in ids):
        raise ValueError('Need unique integer IDs')
    if len(ids) < size: raise ValueError('Insufficient TRAIN pool')
    return sorted(ids, key=lambda i: (hashlib.sha256(f'{SEED}:{i}'.encode()).hexdigest(), i))[:size]


def token_length(ids):
    if not ids or ids[0] != 1 or any(type(t) is not int or t < 0 for t in ids):
        raise ValueError('Bad token path')
    length = 0; ended = False
    for t in ids[1:]:
        if ended:
            if t != 0: raise ValueError('Non-PAD after EOS')
        else:
            if t < 2: raise ValueError('BOS/PAD before EOS')
            length += 1; ended = t == 2
    if not 1 <= length <= 20: raise ValueError('Bad generated length')
    return length, not ended


def length_gap(a, b):
    if min(a, b) <= 0: raise ValueError('Empty token length')
    return abs(a - b) / max(a, b)


def pair_options(rows):
    unique = []; seen = set()
    for row in sorted(rows, key=lambda r: r['beam_rank']):
        text = ' '.join(row['caption'].split())
        if text and text not in seen: unique.append(row); seen.add(text)
    clean = [r for r in unique if not r['flagged']]
    flagged = [r for r in unique if r['flagged']]
    quality = [(c, r) for c in clean for r in flagged
               if c['cider_raw'] - r['cider_raw'] >= RULE['cider_delta_raw'] - 1e-12]
    pairs = [dict(image_id=c['image_id'], chosen_rank=c['beam_rank'], rejected_rank=r['beam_rank'],
                  chosen=c['caption'], rejected=r['caption'], chosen_cider_raw=c['cider_raw'],
                  rejected_cider_raw=r['cider_raw'], delta_cider_x100=100 * (c['cider_raw'] - r['cider_raw']),
                  chosen_length=c['length'], rejected_length=r['length'],
                  relative_length_gap=length_gap(c['length'], r['length']),
                  chosen_supported_objects=c['supported_objects'],
                  rejected_flagged_objects=r['flagged_objects'])
             for c, r in quality if length_gap(c['length'], r['length']) <= RULE['length_gap_fraction'] + 1e-12]
    pairs.sort(key=lambda p: (-p['chosen_cider_raw'], -p['rejected_cider_raw'],
                              p['chosen_rank'], p['rejected_rank']))
    empty=sum(not r['caption'].strip() for r in rows)
    return pairs, dict(unique=len(unique), empty=empty, duplicates=len(rows)-empty-len(unique),
                       distinct=len(unique) >= 2, mixed=bool(clean and flagged),
                       cidermargin=bool(quality), length=bool(pairs))


def wilson(successes, total):
    if not 0 <= successes <= total: raise ValueError('Invalid binomial counts')
    if not total: return None
    z = 1.959963984540054; p = successes / total; den = 1 + z*z/total
    mid = (p + z*z/(2*total)) / den
    half = z * math.sqrt(p*(1-p)/total + z*z/(4*total*total)) / den
    return [max(0., mid-half), min(1., mid+half)]


def descriptive(values):
    values = sorted(values)
    if not values: return dict(n=0, mean=None, median=None, minimum=None, maximum=None)
    n = len(values)
    return dict(n=n, mean=sum(values)/n, median=(values[(n-1)//2]+values[n//2])/2,
                minimum=values[0], maximum=values[-1])


def validate_beams(rows, expected):
    if len(rows) != len(expected) or {r['image_id'] for r in rows} != set(expected):
        raise ValueError('Missing/duplicate/foreign candidate images; no partial analysis')
    for row in rows:
        beams = row['candidates']
        if len(beams) != 5 or [b['beam_rank'] for b in beams] != list(range(5)):
            raise ValueError('Need exactly5 ordered beam records')
        for b in beams:
            length, truncated = token_length(b['token_ids'])
            if length != b['length'] or truncated != b['truncated'] or not math.isfinite(b['logprob_sum']):
                raise ValueError('Changed length/log-prob contract')
        if any(a['logprob_sum'] < b['logprob_sum'] for a, b in zip(beams, beams[1:])):
            raise ValueError('Beam scores not ordered')


def manual_sample(representatives):
    return sorted(representatives, key=lambda p: digest([SEED, 'manual', p['image_id']]))[:RULE['manual_images']]


def manual_outcome(labels, key):
    """All reviewed pairs remain in denominator, including tie and unclear."""
    if len(labels) != len(key) or {r['pair_id'] for r in labels} != set(key):
        raise ValueError('Incomplete/duplicate/foreign manual labels')
    counts = Counter()
    for row in labels:
        label = row['choice']
        if label not in ('A', 'B', 'tie', 'unclear'): raise ValueError('Unfinished manual label')
        counts['matched' if label == key[row['pair_id']]['chosen_side'] else
               label if label in ('tie', 'unclear') else 'reversed'] += 1
    n = len(labels); matched = counts['matched']; reversed_ = counts['reversed']
    return dict(n=n, counts=dict(counts), match_rate=matched/n if n else None,
                reverse_rate=reversed_/n if n else None, match_CI95=wilson(matched, n),
                reverse_CI95=wilson(reversed_, n),
                manual_gate=n == 200 and matched/n >= .9 and reversed_/n <= .05)
