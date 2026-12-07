"""Saved-statistics analysis only: exact McNemar and paired image bootstrap."""
import csv
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import numpy as np
from bootstrap import load, resample, features, weighted_statistics, interval, METRICS

HERE = Path(__file__).resolve().parent
PAIRS = {
    'O_CE43': ('full_ce43_dc', 'full_ce43_dco'),
    'O_SCST43': ('full_scst43_dc', 'full_scst43_dco'),
    'M3_CE42': ('m2_ce42', 'full_ce42_d'),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_mcnemar(b, c):
    if not isinstance(b, int) or not isinstance(c, int) or min(b, c) < 0:
        raise ValueError('Expected nonnegative integer discordant counts')
    n = b + c
    return min(Fraction(1), Fraction(2 * sum(math.comb(n, k) for k in range(min(b, c) + 1)), 2 ** n))


def holm(values):
    result = [None] * len(values)
    running = Fraction(0)
    for rank, index in enumerate(sorted(range(len(values)), key=values.__getitem__)):
        running = max(running, min(Fraction(1), (len(values) - rank) * values[index]))
        result[index] = running
    return result


def paired_flags(before, after, ids):
    before, after = np.asarray(before, bool), np.asarray(after, bool)
    ids = np.asarray(ids)
    if before.ndim != 1 or before.shape != after.shape or len(ids) != len(before) or len(set(ids)) != len(ids):
        raise ValueError('Expected equally sized vectors with unique image IDs')
    b, c = before & ~after, ~before & after
    return dict(both_flagged=int((before & after).sum()), b=int(b.sum()), c=int(c.sum()),
                both_clear=int((~before & ~after).sum()), b_image_ids=ids[b].tolist(), c_image_ids=ids[c].tolist())


def delta_pmf(n, b, c):
    if n <= 0 or min(b, c) < 0 or b + c > n:
        raise ValueError('Invalid category counts')
    # One bootstrap image contributes -1 with probability b/n and +1 with c/n.
    p = np.array([1.0])
    kernel = np.array([b, n-b-c, c], float) / n
    for _ in range(n):
        p = np.convolve(p, kernel)
    return np.arange(-n, n+1), p / p.sum()


def pmf_interval(n, b, c, alpha=.05):
    values, probabilities = delta_pmf(n, b, c)
    indices = np.searchsorted(np.cumsum(probabilities), [alpha/2, 1-alpha/2])
    return (values[indices] * 100 / n).tolist()


def main():
    began = time.monotonic()
    old_path = HERE / 'RESULT.json'
    old_sha = sha(old_path)
    old = json.loads(old_path.read_bytes())
    manifest, ids, labels, raw = load()
    arms = manifest['arms']
    chosen = list(dict.fromkeys(a for pair in PAIRS.values() for a in pair))
    data = raw[:, [arms.index(a) for a in chosen], :]
    groups, draws_by_group, rows, checks = {}, {}, [], []

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        checks.append(name)

    for group, seed in [('val2017', 20261207), ('train2017', 20261208)]:
        mask = labels == group
        x, image_ids = data[mask], np.asarray(ids)[mask]
        n = len(x)
        point = weighted_statistics(features(x), np.ones((1,n)), n)[0]
        print('CPU statistics 2b:', group, n, 'images; 100000 paired bootstrap', flush=True)
        draws = resample(x, 100000, seed, progress=True)
        draws_by_group[group] = draws
        output = {}
        for pair, (before, after) in PAIRS.items():
            a, z = chosen.index(before), chosen.index(after)
            flags = paired_flags(x[:,a,1] > 0, x[:,z,1] > 0, image_ids)
            p = exact_mcnemar(flags['b'], flags['c'])
            metrics = {k: dict(before=float(point[a,j]), after=float(point[z,j]),
                difference=float(point[z,j]-point[a,j]), ci95_pointwise=interval(draws[:,z,j]-draws[:,a,j]))
                for j,k in enumerate(METRICS)}
            item = dict(before_arm=before, after_arm=after, images=n, flags=flags, metrics=metrics,
                exact_mcnemar_two_sided=float(p), exact_p_fraction=str(p))
            check('four cells '+group+'/'+pair, flags['both_flagged']+flags['b']+flags['c']+flags['both_clear']==n)
            check('net flags '+group+'/'+pair, abs(metrics['CHAIRs_percent']['difference']-(flags['c']-flags['b'])*100/n)<1e-12)
            for j,k in enumerate(METRICS):
                for pos,arm in [(a,before),(z,after)]:
                    check('old point '+group+'/'+pair+'/'+arm+'/'+k,
                        abs(point[pos,j]-old['groups'][group]['metrics'][arm][k]['point'])<1e-10)
            if pair.startswith('O_'):
                stage = pair[2:]
                prior = old['groups'][group]['comparisons_DCO_minus_DC'][stage]
                check('old b/c '+group+'/'+pair, flags['b']==prior['paired_flags']['DC_flagged_DCO_clear'] and flags['c']==prior['paired_flags']['DC_clear_DCO_flagged'])
                for k in METRICS:
                    check('reproduced old CI '+group+'/'+pair+'/'+k,
                        np.allclose(metrics[k]['ci95_pointwise'],prior[k]['ci95_pointwise'],rtol=0,atol=1e-10))
            output[pair] = item
            rows.append((group,pair,item,p))
        groups[group] = dict(images=n,seed=seed,comparisons=output)

    adjusted = holm([r[3] for r in rows])
    for (_,_,item,_), p_adj in zip(rows,adjusted):
        item['mcnemar_holm_six'] = float(p_adj)
        item['holm_reject_at_005'] = p_adj < Fraction(1,20)

    val = groups['val2017']['comparisons']
    ce, scst = val['O_CE43']['flags'], val['O_SCST43']['flags']
    ce_delta = {i:-1 for i in ce['b_image_ids']} | {i:1 for i in ce['c_image_ids']}
    scst_delta = {i:-1 for i in scst['b_image_ids']} | {i:1 for i in scst['c_image_ids']}
    audit = dict(n=593,CE_b=ce['b'],CE_c=ce['c'],SCST_b=scst['b'],SCST_c=scst['c'],
        same_discordant_counts=(ce['b'],ce['c'])==(scst['b'],scst['c']),
        same_image_delta_vector=ce_delta==scst_delta,
        common_b_ids=sorted(set(ce['b_image_ids']) & set(scst['b_image_ids'])),
        common_c_ids=sorted(set(ce['c_image_ids']) & set(scst['c_image_ids'])),
        exact_finite_bootstrap_ci95_pp=pmf_interval(593,ce['b'],ce['c']),
        exact_finite_bootstrap_ci99_1667_pp=pmf_interval(593,ce['b'],ce['c'],.05/6),
        explanation='Same n/b/c gives exactly the same marginal empirical bootstrap law for CHAIRs differences, even with different image IDs. Individual replicate deltas need not match. Finite-PMF computation is an audit of bootstrap percentiles, not an exact confidence-coverage guarantee or McNemar interval.')
    check('equal discordant counts audit',audit['same_discordant_counts'])
    for key in ('O_CE43','O_SCST43'):
        check('finite PMF matches CI '+key,np.allclose(audit['exact_finite_bootstrap_ci95_pp'],val[key]['metrics']['CHAIRs_percent']['ci95_pointwise'],rtol=0,atol=1e-10))
    a,z = [chosen.index(x) for x in PAIRS['M3_CE42']]
    interactions = {}
    for j,k in enumerate(METRICS):
        d = {g:draws_by_group[g][:,z,j]-draws_by_group[g][:,a,j] for g in groups}
        point = groups['train2017']['comparisons']['M3_CE42']['metrics'][k]['difference']-val['M3_CE42']['metrics'][k]['difference']
        interactions[k] = dict(difference_train_minus_val=point,ci95_pointwise=interval(d['train2017']-d['val2017']))
    for pair in PAIRS:
        b = sum(groups[g]['comparisons'][pair]['flags']['b'] for g in groups)
        c = sum(groups[g]['comparisons'][pair]['flags']['c'] for g in groups)
        if pair.startswith('O_'):
            totals = [old['groups'][g]['comparisons_DCO_minus_DC'][pair[2:]]['paired_flags'] for g in groups]
            check('group union b/c '+pair,b==sum(t['DC_flagged_DCO_clear'] for t in totals) and c==sum(t['DC_clear_DCO_flagged'] for t in totals))
        else:
            check('group union net M3',b-c==manifest['sources']['m2_ce42']['full_TEST_counts']['hallucinated_captions']-manifest['sources']['full_ce42_d']['full_TEST_counts']['hallucinated_captions'])
    check('previous result immutable',sha(old_path)==old_sha)
    result = dict(status='2B_COMPLETE',date='2026-12-07',groups=groups,same_CI_audit=audit,
        M3_interaction=interactions,mcnemar='Exact two-sided conditional binomial; no mid-p, no asymptotic correction',
        multiplicity='Holm family of six new McNemar tests: four O and two M2–Full; differs from previous six bootstrap contrasts',
        bootstrap_replicates_per_group=100000,bootstrap='Paired images; PCG64 seeds20261207/08; percentile95 pointwise',
        source_input_sha256=sha(HERE/'PAIRED_INPUT.csv'),prior_result_sha256=old_sha,
        protocol_sha256=sha(HERE/'PROTOCOL_2B.md'),code_sha256=sha(Path(__file__)),
        CPU_seconds=time.monotonic()-began,model_inference=False,scorers_executed=False,
        limits=['Retrospective exposed TEST and one CE seed42 for M3; no training-seed variance.',
          '593 val2017 images are detector-validation, not wholly clean or independently unseen.',
          'M2 vs Full adds all M3 and 3944448 trainable parameters, not isolated text/mask/grounding; historical I/O staging differs.',
          'CHAIR flags concern COCO object mentions only, not overall caption correctness.',
          'CIDEr saved scores retain original full-TEST reference IDF; CHAIRi uses ratio of mention totals.',
          'McNemar assesses CHAIRs binary paired flags only; not CIDEr or CHAIRi.'])
    (HERE/'RESULT_2B.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (HERE/'MCNEMAR_2B.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['group','comparison','images','both_flagged','b_fixed','c_new','both_clear','CHAIRs_before','CHAIRs_after','delta_pp','ci95_low','ci95_high','exact_p_two_sided','p_Holm6'])
        for group,pair,item,p in rows:
            flags=item['flags']; m=item['metrics']['CHAIRs_percent']
            w.writerow([group,pair,item['images'],flags['both_flagged'],flags['b'],flags['c'],flags['both_clear'],m['before'],m['after'],m['difference'],*m['ci95_pointwise'],float(p),item['mcnemar_holm_six']])
    with (HERE/'M2_FULL_EFFECTS_2B.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['group','images','metric','M2','Full','Full_minus_M2','ci95_low','ci95_high'])
        for group in groups:
            for k,m in groups[group]['comparisons']['M3_CE42']['metrics'].items():
                w.writerow([group,groups[group]['images'],k,m['before'],m['after'],m['difference'],*m['ci95_pointwise']])
    (HERE/'CHECKS_2B.json').write_text(json.dumps(dict(status='PASS',checks_passed=len(checks),checks=checks),indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(groups=groups,audit=audit,interaction=interactions,checks=len(checks),CPU_seconds=result['CPU_seconds']),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
