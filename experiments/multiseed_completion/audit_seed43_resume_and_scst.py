"""Verify saved metadata/caption arithmetic; no Torch or scorer execution."""
from pathlib import Path
import hashlib,json,math
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(name,ok):
    assert ok,name
    checks.append(name)
def close(a,b):return math.isfinite(a) and abs(a-b)<1e-10
def validate_cache(c):
    m=read(c/'ARCHIVE_MANIFEST.json')
    for f in m['files']:check(c.name+'/'+f['name'],sha(c/f['name'])==f['sha256'])
    return m['zip_sha256']

c=P/'m2_43_resume1_cache';zip_m2=validate_cache(c)
old=P/'m2_43_review_cache'
source=read(c/'source_receipt.json');identity=read(c/'identity.json')
check('M2 training source unchanged',source==read(old/'source_receipt.json') and identity==read(old/'identity.json'))
for name,h in source['sha256'].items():check('M2 embedded '+name,sha(c/'source'/name)==h)
binding=read(c/'resume_binding.json')
check('M2 correct resume source',binding['version']=='ducanh3/notebook7bc83c4c76/231' and binding['updates']==135266 and binding['identity']==identity)
state=read(c/'progress.json');result=read(c/'result.json');status=read(c/'run_status.json')
check('M2 completed CE10',status['complete'] and state['epoch']==11 and state['updates']==177110 and state['caption_events']==5667470)
check('M2 no TEST SCST rerank',all(not status[k] and not result[k] for k in ['test_used','SCST','reranking']))
history=state['history'];oldstate=read(old/'progress.json')
check('M2 preserved first seven VALID epochs',history[:7]==oldstate['history'])
check('M2 resumed log prefix',(c/'training.jsonl').read_bytes().startswith((old/'training.jsonl').read_bytes()))
latest=read(c/'checkpoint_receipt.json');best=read(c/'best_receipt.json')
check('M2 log receipt',sha(c/'training.jsonl')==latest['training_log_sha256'])
check('M2 best first max VALID',best['epoch']==state['best_epoch']==max(history,key=lambda r:r['CIDEr'])['epoch']==8 and best['CIDEr']==state['best_CIDEr'])
ids=None
for h in history:
    d=c/'evaluations'/f"epoch_{h['epoch']:02d}"
    for name,value in h['files_sha256'].items():check('M2 VALID file '+str(h['epoch'])+'/'+name,sha(d/name)==value)
    rows=read(d/'val_rank0.json')+read(d/'val_rank1.json');these={r['coco_id'] for r in rows}
    if ids is None:ids=these
    scores=read(d/'cider_per_image.json');workers=[read(d/f'worker{r}.json') for r in [0,1]]
    check('M2 VALID IDs '+str(h['epoch']),len(rows)==len(these)==5000 and these==ids and len(scores)==5000 and {r['coco_id'] for r in scores}==ids)
    check('M2 VALID score arithmetic '+str(h['epoch']),close(sum(r['CIDEr'] for r in scores)/5000,h['CIDEr']) and close(sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers),h['NLL']) and close(sum(len(r['caption'].split()) for r in rows)/5000,h['mean_words']))
for epoch,m in result['metrics_by_epoch'].items():
    d=c/'quality'/f'epoch_{int(epoch):02d}';sent=read(d/'chair_output.json')['sentences']
    ev=c/'evaluations'/f'epoch_{int(epoch):02d}';caps={r['coco_id']:r['caption'] for r in read(ev/'val_rank0.json')+read(ev/'val_rank1.json')}
    check('M2 CHAIR same captions '+epoch,len(sent)==5000 and {r['image_id'] for r in sent}==ids and all(r['caption']==caps[r['image_id']] for r in sent))
    counts=dict(images=5000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in sent),hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in sent),object_mentions=sum(len(r['mscoco_generated_words']) for r in sent),recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in sent),reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in sent))
    check('M2 CHAIR arithmetic '+epoch,counts==m['counts'] and close(counts['hallucinated_captions']/5000,m['CHAIRs']) and close(counts['hallucinated_mentions']/counts['object_mentions'],m['CHAIRi']) and close(counts['recalled_unique']/counts['reference_unique'],m['Recall']))
contracts=[read(c/f'bank_only_contract_rank{r}.json') for r in [0,1]]
check('M2 both rank contracts',all(r['passed'] and r['trainable_parameters']==49239288 and r['M3_removed'] and r['M1_M2_retained'] for r in contracts))
m2=dict(source_version='ducanh3/notebook7bc83c4c76/232',zip_sha256=zip_m2,status='CE10_COMPLETE_NO_TEST',best=best,latest=latest,metrics_VALID=result['metrics_by_epoch'],updates=state['updates'],worker_resume_seconds=read(c/'training_complete.json')['worker_seconds'],earlier_worker_time_excluded=True)

c=P/'baseline43_scst_run3_cache';zip_scst=validate_cache(c)
source=read(c/'source_receipt.json')['sha256']
for name,h in source.items():check('SCST source '+name,sha(c/'source'/name)==h)
ident=read(c/'identity_rank0.json');training=read(c/'training_complete.json');status=read(c/'run_status.json')
check('SCST rank identities match',ident==read(c/'identity_rank1.json'))
check('SCST source CE43 v3',read(c/'checkpoint_source.json')['version']=='ducanh2403/baseline-ce-seed43-fresh-ce10/3' and ident['source_sha256']=='1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc')
check('SCST matched recipe',ident['seed']==4342 and ident['XE_seed']==43 and ident['epochs']==2 and ident['beams']==5 and ident['global_batch']==32 and ident['maximum']==20 and ident['CE_weight']==0 and ident['learning_rate']==4e-6 and ident['source_hashes']==source and ident['precision']=='FP32')
check('SCST completed two epochs',training['complete'] and training['updates']==7082 and training['epochs']==2 and training['cumulative_image_events']==226574)
endpoints={}
for epoch in [1,2]:
    r=read(c/f'epoch{epoch}/pilot_checkpoint_receipt.json')
    check('SCST epoch endpoint '+str(epoch),r['epoch']==epoch and r['updates']==3541*epoch and r['cursor_images']==113287 and r['identity']==ident and r['source_sha256']==ident['source_sha256'])
    endpoints[str(epoch)]=r['sha256']
logs=[json.loads(l) for l in (c/'training.jsonl').read_text().splitlines()]
check('SCST finite progress',all(math.isfinite(r[k]) for r in logs for k in ['SCST','mean_beam_reward','mean_absolute_advantage','mean_grad_norm','seconds']) and all(a['updates']<b['updates'] for a,b in zip(logs,logs[1:])) and logs[-1]['updates']==7082)
check('SCST no scored captions',not status['complete'] and status['phase']=='VALID_epoch1' and not status['test_started'] and not list((c/'VALID_epoch1').glob('captions_rank*.json')))
check('SCST exact runtime rejection',ident['torch']=='2.11.0+cu130' and read(c/'training_runtime.json')['torch_version']=='2.11.0+cu130' and "training!='2.11.0+cu128'" in (c/'source/test199_data.py').read_text() and 'Unreviewed Torch runtime' in (c/'notebook.log').read_text())
scst=dict(source_version='ducanh2403/baseline-ce-seed43-fresh-ce10/14',CE_source_version='ducanh2403/baseline-ce-seed43-fresh-ce10/3',zip_sha256=zip_scst,status='TRAINING_COMPLETE_EVALUATION_RUNTIME_GUARD_BLOCKED',training=training,latest=read(c/'checkpoint_receipt.json')['sha256'],endpoints=endpoints,torch_training=ident['torch'],VALID_metrics=None,TEST_metrics=None,need_retrain=False,binary_verification='Receipts only; checkpoint binaries are not inside review ZIP. Verify SHA on user-run recovery.')
baseline=read(P/'SEED43_RUN1_RESULTS.json')['baseline43']['metrics']['8']
full=read(P.parent/'clip_patch_baseline/CSA_PER_CAPTION_H5_SEED43_FULL_XE10_RESULT.json')['result']['metrics_by_epoch']['8']
report=dict(date='2026-12-09',m2=m2,baseline_SCST=scst,VALID_CE_seed43=dict(Baseline=baseline,M2=result['metrics_by_epoch']['8'],Full=full),checks_count=len(checks),checks=checks,model_or_scorer_executed=False,manuscript_modified=False)
(P/'SEED43_RESUME_SCST_RUN3_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(dict(checks=len(checks),m2=m2['status'],baseline_scst=scst['status'],VALID_CE={k:{m:round(v[m]*100,4) for m in ['CIDEr','CHAIRs','CHAIRi','Recall']} for k,v in report['VALID_CE_seed43'].items()}),ensure_ascii=False,indent=2))
