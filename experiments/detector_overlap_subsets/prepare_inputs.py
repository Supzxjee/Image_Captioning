"""Join saved per-image CIDEr/CHAIR counts. No model or caption metric scorer."""
import csv
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(raw): return hashlib.sha256(raw).hexdigest()


def indexed(rows, key):
    result = {int(r[key]): r for r in rows}
    if len(result) != len(rows): raise ValueError('Duplicate COCO ID')
    return result


def prepare():
    sealed = read(ROOT/'experiments/detector_training_overlap/RESULT.json')
    groups = {g: set(sealed['intersection_ids'][g]) for g in ('val2017', 'train2017')}
    if len(groups['val2017']) != 593 or len(groups['train2017']) != 4407 or groups['val2017'] & groups['train2017']: raise ValueError('Wrong subset IDs')
    ids = sorted(groups['val2017'] | groups['train2017'])
    check_ids = read(ROOT/'experiments/clip_patch_baseline/TEST199_LOCK.json')['expected_test_ids']
    if ids != check_ids: raise ValueError('Subset union differs from pipeline TEST')
    # Reuse existing cached-file receipts rather than reopening previously reviewed ZIPs.
    cache_checks = []
    for folder,receipt_name in [('matched_visual_baseline/test_review_cache','ARCHIVE_MANIFEST.json'),
        ('bank_only_ablation/test_v245_review_cache','ARCHIVE_MANIFEST.json'),('test_ablation_bootstrap/full_review_cache','ARCHIVE_MANIFEST.json'),
        ('rerank_without_object/run1_review_cache','ZIP_INVENTORY.json'),('rerank_without_object/ce_v183_review_cache','ZIP_INVENTORY.json'),
        ('rerank_component_ablation/run_v2_review_cache','ZIP_INVENTORY.json')]:
        base=ROOT/'experiments'/folder;receipt=read(base/receipt_name)
        files=receipt['files']
        expected=files.items() if isinstance(files,dict) else ((item['name'],item['sha256']) for item in files)
        for name,value in expected:
            if digest((base/name).read_bytes())!=value:raise ValueError('Changed previously audited cache '+folder+'/'+name)
        cache_checks.append(folder+' existing file seals PASS')
    bundles, source_hashes, arms, provenance, expected_ref = {}, {}, {}, {}, None
    checks = cache_checks

    def raw_file(base, name, member=None):
        path = base/name if member is None else base
        if member is None:
            raw = path.read_bytes()
        else:
            if path not in bundles:
                bundles[path] = read(path)
                source_hashes[str(path.relative_to(ROOT.parent)).replace('\\','/')] = digest(path.read_bytes())
            bundle = bundles[path]
            raw = bundle['texts' if 'texts' in bundle else 'files'][member].encode('utf-8')
        label = str(path.relative_to(ROOT.parent)).replace('\\','/') + (('::'+member) if member else '')
        source_hashes[label] = digest(raw)
        return raw

    def add(name, label, base, names, result_name, metric_policy=None, bundle=False, checkpoint_source=None, output_source=None, seed=None):
        nonlocal expected_ref
        def raw(n): return raw_file(base, n, n if bundle else None)
        result = json.loads(raw(result_name))
        expected = result['metrics'] if metric_policy is None else result['metrics'][metric_policy]
        score_raw, chair_raw, caption_raw, ref_raw = (raw(n) for n in names)
        scores = indexed(json.loads(score_raw), 'coco_id')
        chair = indexed(json.loads(chair_raw)['sentences'], 'image_id')
        captions = indexed(json.loads(caption_raw), 'coco_id')
        refs = indexed(json.loads(ref_raw), 'coco_id')
        if any(sorted(m) != ids for m in (scores, chair, captions, refs)): raise ValueError('Wrong cohort '+name)
        if expected_ref is None: expected_ref = refs
        if refs != expected_ref: raise ValueError('Changed reference corpus '+name)
        rows = []
        for i in ids:
            if chair[i]['caption'] != captions[i]['caption']: raise ValueError('CHAIR caption linkage '+name)
            h, o = len(chair[i]['mscoco_hallucinated_words']), len(chair[i]['mscoco_generated_words'])
            c = float(scores[i]['CIDEr'])
            if not math.isfinite(c) or c < 0 or not 0 <= h <= o: raise ValueError('Invalid score/count '+name)
            rows.append([c,h,o])
        sums = dict(images=5000, hallucinated_captions=sum(h>0 for c,h,o in rows), hallucinated_mentions=sum(h for c,h,o in rows), object_mentions=sum(o for c,h,o in rows))
        reconstructed = dict(CIDEr=sum(c for c,h,o in rows)/5000, CHAIRs=sums['hallucinated_captions']/5000, CHAIRi=sums['hallucinated_mentions']/sums['object_mentions'])
        for metric, point in reconstructed.items():
            if abs(point-expected[metric]) > 1e-10: raise ValueError('Historical aggregate mismatch '+name+'/'+metric)
        arms[name] = rows
        provenance[name] = dict(label=label, seed=seed, checkpoint_sha256=result['checkpoint_sha256'],
             checkpoint_source=checkpoint_source or result.get('source_version', result.get('checkpoint_source')),
             output_source=output_source, full_TEST_metrics=reconstructed, full_TEST_counts=sums,
             per_image_files_sha256=dict(zip(names,map(digest,(score_raw,chair_raw,caption_raw,ref_raw)))))
        checks.append(name+': 5000 unique IDs, references/caption linkage, finite CIDEr, integer counts and all3 historical metrics PASS')

    exp = ROOT/'experiments'
    normal = ['cider_per_image.json','chair_output.json','captions.json','test_references.json']
    add('baseline_ce42','Baseline CE seed42 · D',exp/'matched_visual_baseline/test_review_cache',normal,'result.json',checkpoint_source='ducanh3/notebook7bc83c4c76/188',output_source='ducanh3/notebook7bc83c4c76/189',seed=42)
    add('m2_ce42','M2-only CE seed42 · D',exp/'bank_only_ablation/test_v245_review_cache',normal,'result.json',checkpoint_source='ducanh2403/2-vi-cai-kia-qua-nhieu/245',output_source='ducanh2403/2-vi-cai-kia-qua-nhieu/248',seed=42)
    add('full_ce42_d','Full CE seed42 · D',exp/'test_ablation_bootstrap/full_review_cache',normal,'result.json',seed=42)
    cache42 = HERE/'source_cache/full42_rerank'
    receipt42 = read(cache42/'SOURCE_RECEIPT.json')
    if receipt42['archive_sha256'] != 'b2fd599ac86221a1e297113e248476bbb52882efd1ea1c11999f058649da19c3': raise ValueError('Wrong CE42 rerank source archive')
    for item in receipt42['members']:
        if digest((cache42/item['name']).read_bytes()) != item['sha256']: raise ValueError('Changed CE42 rerank source cache')
    add('full_ce42_dco','Full CE seed42 · D+C+O',cache42,['rerank/clip_object_fixed_cider_per_image.json','rerank/clip_object_fixed_chair_output.json','rerank/clip_object_fixed_captions.json','rerank/test_references.json'],'rerank/result.json','clip_object_fixed',seed=42,output_source='historical audited CE42 rerank archive; version not restated')
    for policy in ('D','DC'):
        add('full_ce43_'+policy.lower(),'Full CE seed43 · '+('D' if policy=='D' else 'D+C'),exp/'rerank_without_object/run1_review_cache',[policy+'_cider_per_image.json',policy+'_chair_output.json',policy+'_captions.json','references.json'],'result.json',policy,seed=43,checkpoint_source='ducanh3/notebook7bc83c4c76/179',output_source='ducanh3/notebook7bc83c4c76/225')
    add('full_ce43_dco','Full CE seed43 · D+C+O',exp/'rerank_without_object/ce_v183_review_cache/rerank',['clip_object_fixed_cider_per_image.json','clip_object_fixed_chair_output.json','clip_object_fixed_captions.json','test_references.json'],'result.json','clip_object_fixed',seed=43,checkpoint_source='ducanh3/notebook7bc83c4c76/179',output_source='ducanh3/notebook7bc83c4c76/183')
    for policy in ('D','DC','DCO'):
        add('full_scst43_'+policy.lower(),'Full SCST2 seed43 · '+{'D':'D','DC':'D+C','DCO':'D+C+O'}[policy],exp/'rerank_component_ablation/run_v2_review_cache',[policy+'_cider_per_image.json',policy+'_chair_output.json',policy+'_captions.json','references.json'],'result.json',policy,seed=43,checkpoint_source='ducanh3/notebook7bc83c4c76/202',output_source='ducanh3/notebook7bc83c4c76/223')
    baseline_bundle = ROOT/'tmp/review_cache/baseline_parallel3_v188_beam_scst2_run1/archive_text.json'
    add('baseline_scst42','Baseline SCST2 seed42 · D',baseline_bundle,['TEST_epoch2/'+n for n in normal],'TEST_epoch2/result.json',bundle=True,seed=42,checkpoint_source='baseline SCST2 after CE v188',output_source='user-reported version209; owner/slug not independently confirmed')
    if provenance['full_ce42_d']['checkpoint_sha256'] != provenance['full_ce42_dco']['checkpoint_sha256']: raise ValueError('CE42 rerank checkpoint mismatch')
    if len({provenance['full_ce43_'+p]['checkpoint_sha256'] for p in ('d','dc','dco')}) != 1: raise ValueError('CE43 checkpoint mismatch')
    if len({provenance['full_scst43_'+p]['checkpoint_sha256'] for p in ('d','dc','dco')}) != 1: raise ValueError('SCST43 checkpoint mismatch')
    output = HERE/'PAIRED_INPUT.csv'
    with output.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['coco_id','detector_split']+[a+'_'+k for a in arms for k in ('CIDEr','hallucinated_mentions','object_mentions')])
        for j,i in enumerate(ids):writer.writerow([i,'val2017' if i in groups['val2017'] else 'train2017']+[v for a in arms for v in arms[a][j]])
    manifest=dict(status='SAVED_INPUTS_PAIRED_VERIFIED',images=5000,groups={g:len(v) for g,v in groups.items()},arms=list(arms),
        input_sha256=digest(output.read_bytes()),subset_definition_sha256=digest((exp/'detector_training_overlap/RESULT.json').read_bytes()),
        sources=provenance,source_hashes=source_hashes,checks=checks,
        CIDEr_IDF='Fixed original full TEST reference corpus; mean saved per-image score, no scorer rerun or subset-IDF fitting',
        model_inference=False,metric_scorers_run=False)
    (HERE/'INPUT_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(images=5000,groups=manifest['groups'],arms=len(arms),full_points={a:v['full_TEST_metrics'] for a,v in provenance.items()}),indent=2),flush=True)


if __name__=='__main__':prepare()
