"""Replay cached source seals/counts/statistics only; no models, Torch or scorers."""
import hashlib
import json
import math
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
CACHE=HERE.parents[1]/'tmp/review_cache/m3_null_prompt_pilot500_run1/archive_text.json'


def audit():
    archive=json.loads(CACHE.read_text(encoding='utf-8'));texts=archive['texts']
    read=lambda n:json.loads(texts[n])
    sha=lambda n:hashlib.sha256(texts[n].encode()).hexdigest()
    checks=[]
    def check(name,test):
        if not test:raise AssertionError(name)
        checks.append(name)
    near=lambda a,b:math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    sources=read('source_receipt.json');check('exact prepared42 sources',sources==manifest['source_sha256'])
    for name,digest in sources.items():check('source '+name,sha('source/'+name)==digest)
    cfg,status=read('protocol.json'),read('run_status.json')
    check('complete noTEST/rerank/retries',status['complete'] and status['phase']=='complete'
          and not any(status[k] for k in ('test_used','reranking','auto_restart')))
    check('exact v202 parent',read('checkpoint_source.json')['sha256']==manifest['checkpoint_sha256']
          and status['source_checkpoint_sha256']==manifest['checkpoint_sha256']
          and status['source_version']==manifest['source_version'])
    cohort=read('cohort.json');ids=cohort['valid_ids'];train=cohort['train_ids']
    raw={k:v for k,v in cohort.items() if k!='sha256'}
    digest=hashlib.sha256(json.dumps(raw,separators=(',',':'),sort_keys=True).encode()).hexdigest()
    check('sealed cohort',digest==cohort['sha256']==cfg['cohort_sha256'])
    check('16000 distinct TRAIN1000distinctVALID nooverlap',len(train)==len(set(train))==16000
          and len(ids)==len(set(ids))==1000 and not set(train)&set(ids))
    check('VALID cache subset',set(ids)<=set(read('test_lock.json')['expected_test_ids']))
    check('fixed vocabulary',sha('vocabulary.json')==cfg['vocabulary_sha256']=='cc5f48afa9e471c7a8fd9e30ac58df2e47a54fbf4c0e86b6e0e340006b1601fd')
    check('cache patch copies absent',not read('full_epoch_cache.json')['patch_copies'])
    points={};chair_maps={};caption_maps={};usage={};completions={}
    for arm in ('control','null'):
        guard=read(arm+'/preflight.json');complete=read(arm+'/complete.json');receipt=read(arm+'/checkpoint_receipt.json')
        check(arm+' guards',all(guard[k] for k in ('passed','empty_identity','padded_invariance',
              'null_off_native_exact','real_only_attention_matches_native','projected_null_and_output_bias_zero')))
        check(arm+' same source runtime guards',guard['source_hashes']==sources and guard['checkpoint_sha256']==manifest['checkpoint_sha256'])
        check(arm+' full500/16000',complete['complete'] and complete['updates']==500 and complete['train_image_events']==16000
              and complete['cohort_sha256']==cohort['sha256'])
        check(arm+' frozen host verified by run',complete['frozen_before']==complete['frozen_after'])
        check(arm+' checkpoint receipt source',receipt['complete'] and receipt['updates']==500 and receipt['source_hashes']==sources
              and receipt['source_checkpoint_sha256']==manifest['checkpoint_sha256'])
        curve=read(arm+'/training.json')
        check(arm+' training logs20',len(curve)==20 and [r['updates'] for r in curve]==list(range(25,501,25))
              and all(math.isfinite(r['CE']) and r['CE']>0 for r in curve))
        completions[arm]=complete;points[arm]={}
        for point in ('before','after'):
            folder=arm+'/'+point;rows=read(folder+'/captions.json');worker=read(folder+'/worker.json')
            result=read(folder+'/metrics.json');chair=read(folder+'/chair_output.json');per=read(folder+'/cider_per_image.json')
            check(folder+' exact1000captionIDs',len(rows)==1000 and len({r['coco_id'] for r in rows})==1000 and {r['coco_id'] for r in rows}==set(ids))
            mapping={r['coco_id']:r for r in rows};caption_maps[folder]=mapping
            check(folder+' caption seals',worker['captions_sha256']==result['captions_sha256']==sha(folder+'/captions.json'))
            check(folder+' source/cohort binding',worker['complete'] and worker['source_checkpoint_sha256']==manifest['checkpoint_sha256']
                  and worker['cohort_sha256']==cohort['sha256']==result['cohort_sha256'])
            check(folder+' CIDEr mean',len(per)==1000 and {r['coco_id'] for r in per}==set(ids)
                  and near(float(np.mean([r['CIDEr'] for r in per])),result['metrics']['CIDEr']))
            s=chair['sentences'];check(folder+' CHAIR IDs/captions',len(s)==1000 and {r['image_id'] for r in s}==set(ids)
                  and all(r['caption']==mapping[r['image_id']]['caption'] for r in s))
            counts=dict(images=1000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in s),
                  hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in s),
                  object_mentions=sum(len(r['mscoco_generated_words']) for r in s),
                  recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in s),
                  reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in s))
            check(folder+' CHAIR count replay',counts==result['counts'])
            expected=dict(CHAIRs=counts['hallucinated_captions']/1000,
                  CHAIRi=counts['hallucinated_mentions']/counts['object_mentions'],Recall=counts['recalled_unique']/counts['reference_unique'])
            check(folder+' CHAIR ratio replay',all(near(v,result['metrics'][k]) and near(v,chair['overall_metrics'][k]) for k,v in expected.items()))
            check(folder+' NLL/token/length replay',worker['NLL_tokens']==57535 and near(worker['NLL_sum']/worker['NLL_tokens'],result['metrics']['NLL'])
                  and near(np.mean([len(r['caption'].split()) for r in rows]),result['metrics']['mean_words']))
            points[arm][point]=result;chair_maps[folder]={r['image_id']:r for r in s}
        if arm=='null':
            usage[arm]={}
            for point in ('before','after'):
                value=read(arm+'/'+point+'/null_usage.json');usage[arm][point]={}
                for branch,v in value.items():
                    a,s,m=v['active'],v['singleton'],v['multiple']
                    # Independent float32 GPU reductions need a float32-appropriate tolerance.
                    check(point+branch+' usage population',a['count']==s['count']+m['count'] and math.isclose(a['null_mass_sum'],s['null_mass_sum']+m['null_mass_sum'],rel_tol=2e-7,abs_tol=1e-4))
                    usage[arm][point][branch]=dict(mean_null=a['null_mass_sum']/a['count'],high_fraction=a['above_point9']/a['count'],active=a['count'])
    check('same original weights across arms',completions['control']['original_tensor_sha256']==completions['null']['original_tensor_sha256'])
    check('same frozen host across arms',completions['control']['frozen_after']==completions['null']['frozen_after'])
    check('active1040 additional trainable values',completions['null']['trainable_parameters']-completions['control']['trainable_parameters']==1040)
    compare=read('comparison.json')
    for point in ('before','after'):
        for metric,value in points['null'][point]['metrics'].items():
            d=value-points['control'][point]['metrics'][metric]
            check(point+' delta '+metric,near(d,compare['candidate_minus_control'][point][metric]))
    pairs={}
    for first,second in [('control/before','control/after'),('control/before','null/after'),('control/after','null/after')]:
        a,b=chair_maps[first],chair_maps[second]
        check(first+second+' fixedCHAIRgroundtruth',all(set(a[i]['mscoco_gt_words'])==set(b[i]['mscoco_gt_words']) for i in ids))
        pairs[first+' -> '+second]=dict(changed=sum(a[i]['caption']!=b[i]['caption'] for i in ids),
            cleared=sum(bool(a[i]['mscoco_hallucinated_words']) and not bool(b[i]['mscoco_hallucinated_words']) for i in ids),
            newly_flagged=sum(not bool(a[i]['mscoco_hallucinated_words']) and bool(b[i]['mscoco_hallucinated_words']) for i in ids))
    values=[]
    c1={r['coco_id']:r['CIDEr'] for r in read('control/after/cider_per_image.json')}
    c2={r['coco_id']:r['CIDEr'] for r in read('null/after/cider_per_image.json')}
    h1,h2=chair_maps['control/after'],chair_maps['null/after']
    for i in sorted(ids):values.append([c2[i]-c1[i],float(bool(h2[i]['mscoco_hallucinated_words']))-float(bool(h1[i]['mscoco_hallucinated_words']))])
    values=np.asarray(values);rng=np.random.default_rng(20261129)
    samples=np.concatenate([values[rng.integers(0,1000,(250,1000))].mean(1) for _ in range(40)])
    ci=np.quantile(samples,[.025,.975],axis=0).T
    check('10000paired bootstrap replay',np.allclose(ci,[compare['endpoint_paired_CI95'][k] for k in ('CIDEr','CHAIRs')],rtol=1e-12,atol=1e-12))
    check('continuation gate FAIL',not compare['numerical_continue_gate'] and not compare['gates']['CHAIRs_lower_at_least_half_percentage_point'])
    prior=HERE.parent/'beam_scst_epoch2/run1_review_cache/captions.json'
    prior=json.loads(prior.read_text(encoding='utf-8'));prior={r['coco_id']:r for r in prior}
    check('all1000original captions equal archived v202VALID',all(caption_maps['control/before'][i]['caption']==prior[i]['caption'] for i in ids))
    summary=dict(status='M3_NULL_PROMPT_PILOT500_AUDITED_NO_SCALEUP',date='2026-11-29',
          output_version=None,output_version_status='pending user confirmation',
          parent_source=read('checkpoint_source.json'),zip_sha256=archive['zip_sha256'],files=len(archive['inventory']),
          source_files_checked=len(sources),checks_passed=len(checks),points=points,comparison=compare,
          pairs=pairs,usage=usage,workers=completions,
          original_parent_captions_match=True,
          recommendation='Keep original v202. Do not scale this M3-only CE/null-option recipe; no demonstrated object-hallucination gain.',
          limits=['One seed,500-step M3-only CE adaptation from SCST2; not from-scratch architecture comparison.',
                  'VALID1000 subset IDF; do not compare absolute CIDEr to TEST/VALID5000.',
                  'New option perturbs initial captions; endpoint CIDEr gain CI includes0; no equivalence claim.',
                  'CHAIR flags are not human-reviewed visual truth; attribute/action/relation quality not established.',
                  'Checkpoint binaries and patch tensors absent; source/runtime receipts verified, binaries not independently loaded.',
                  'Worker duration includes before/after evaluation, hashing and adaptation, not isolated train time or GPU quota.'],
          local_models_Torch_metric_scorers_or_Kaggle_executed=False)
    (HERE/'RUN1_RESULT.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (HERE/'RUN1_ZIP_MANIFEST.json').write_text(json.dumps(dict(zip_sha256=archive['zip_sha256'],inventory=archive['inventory']),indent=2)+'\n',encoding='utf-8')
    print('Audit PASS:',len(checks),'checks; numerical continuation gate FAIL; no models/scorers run.')


if __name__=='__main__':audit()
