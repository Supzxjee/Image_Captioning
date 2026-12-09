"""Audit existing scores, captions and receipts; no inference or metric scorer."""
from pathlib import Path
import hashlib,json,math,csv
P=Path(__file__).resolve().parent;C=P/'baseline43_scst_v18_cache'
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
checks=[]
def check(n,v):
    assert v,n
    checks.append(n)
def close(a,b):return math.isfinite(a) and abs(a-b)<1e-10
archive=read(C/'ARCHIVE_MANIFEST.json')
for f in archive['files']:check('ZIP cache '+f['name'],sha(C/f['name'])==f['sha256'])
status=read(C/'run_status.json');result=read(C/'result.json');bind=read(C/'recovery_binding.json')
check('evaluation complete',status['complete'] and status['test_started'] and not status['reranking'])
check('v14 and CEv3 source',bind['source_version']=='ducanh2403/baseline-ce-seed43-fresh-ce10/14' and bind['CE_source_version']=='ducanh2403/baseline-ce-seed43-fresh-ce10/3' and not bind['training_executed'])
check('no training in recovery',result['training_executed_in_recovery'] is False)
old=read(P/'baseline43_scst_run3_cache/training_complete.json')
check('training record unchanged',result['training']==old==read(C/'training_complete.json'))
receipt=read(C/'evaluation_source_receipt.json')
for name,value in receipt['evaluation_source_sha256'].items():check('evaluation source '+name,sha(C/'source'/name)==value)
check('training source map retained',receipt['training_source_sha256']==read(P/'baseline43_scst_run3_cache/source_receipt.json')['sha256'])
all_metrics={};captions_by_split={}
for name,epoch in [('VALID_epoch1',1),('VALID_epoch2',2),('TEST_epoch2',2)]:
    d=C/name;test=name.startswith('TEST');r=read(d/'result.json');m=r['metrics']
    export=read(d/'pilot_checkpoint_receipt.json')
    check(name+' endpoint',export['sha256']==bind['endpoint_sha256'][str(epoch)] and export['updates']==3541*epoch and export['identity']['XE_seed']==43 and export['identity']['seed']==4342)
    check(name+' runtime',read(d/'runtime_policy_rank0.json')==read(d/'runtime_policy_rank1.json') and read(d/'runtime_policy_rank0.json')['training_torch']=='2.11.0+cu130' and not read(d/'runtime_policy_rank0.json')['cuda_wheel_changed'])
    rows=read(d/'captions.json');ids={r['coco_id'] for r in rows};caps={r['coco_id']:r['caption'] for r in rows}
    check(name+' 5000 IDs',len(rows)==len(ids)==5000 and ids==set(read(d/'test_lock.json')['expected_test_ids']))
    workers=[read(d/f'worker{i}.json') for i in [0,1]];rankrows=[]
    for i,w in enumerate(workers):
        check(name+' rank'+str(i),w['complete'] and not w['training'] and w['images']==2500 and w['first_GPU_beam_path_check_passed'] and w['checkpoint_sha256']==export['sha256'] and w['caption_sha256']==sha(d/f'captions_rank{i}.json') and w['beams_sha256']==sha(d/f'beams_rank{i}.json'))
        rr=read(d/f'captions_rank{i}.json');beams=read(d/f'beams_rank{i}.json');rankrows+=rr
        check(name+' beam top1 '+str(i),len(beams)==2500 and {b['coco_id'] for b in beams}=={x['coco_id'] for x in rr} and all(len(b['candidates'])==5 and b['candidates'][0]['caption']==caps[b['coco_id']] and all(math.isfinite(x['logprob']) for x in b['candidates']) for b in beams))
    check(name+' merged captions',sorted(rankrows,key=lambda r:r['coco_id'])==rows)
    for mode in (['basic','chair','meteor','spice'] if test else ['basic','chair']):
        metric=read(d/(mode+'.json'))
        for f,h in metric['input_sha256'].items():check(name+'/'+mode+' input '+f,sha(d/f)==h)
        for k,v in metric['metrics'].items():check(name+'/'+mode+' '+k,close(m[k],v))
    scores=read(d/'cider_per_image.json')
    check(name+' CIDEr mean',len(scores)==5000 and {r['coco_id'] for r in scores}==ids and close(sum(r['CIDEr'] for r in scores)/5000,m['CIDEr']))
    if test:
        for metric in ['METEOR','SPICE']:
            scores=read(d/(metric.lower()+'_per_image.json'))
            check('TEST '+metric+' per-image IDs/finite',len(scores)==5000 and {r['coco_id'] for r in scores}==ids and all(math.isfinite(r['score']) for r in scores))
            # METEOR is a corpus score; its sentence scores need not average to it.
            if metric=='SPICE':check('TEST SPICE mean',close(sum(r['score'] for r in scores)/5000,m[metric]))
    sentences=read(d/'chair_output.json')['sentences']
    check(name+' CHAIR matches captions',len(sentences)==5000 and {r['image_id'] for r in sentences}==ids and all(r['caption']==caps[r['image_id']] for r in sentences))
    counts=dict(images=5000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in sentences),hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in sentences),object_mentions=sum(len(r['mscoco_generated_words']) for r in sentences),recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in sentences),reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in sentences))
    check(name+' CHAIR counts',counts==read(d/'chair_counts.json') and close(m['CHAIRs'],counts['hallucinated_captions']/5000) and close(m['CHAIRi'],counts['hallucinated_mentions']/counts['object_mentions']) and close(m['Recall'],counts['recalled_unique']/counts['reference_unique']))
    check(name+' NLL',close(m['NLL'],sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers)))
    all_metrics[name]=dict(metrics=m,counts=counts,checkpoint_sha256=export['sha256'])
    captions_by_split[name]=ids
check('VALID split same between epochs',captions_by_split['VALID_epoch1']==captions_by_split['VALID_epoch2'])
check('VALID and TEST disjoint',not captions_by_split['VALID_epoch1']&captions_by_split['TEST_epoch2'])
full_path=P.parent/'beam_scst_epoch2/RUN1_RESULT.json';full=read(full_path)
full_cache=P.parent/'beam_scst_epoch2/run1_review_cache'
full_ident=read(full_cache/'identity_rank0.json')['parent_identity'];base_ident=read(C/'epoch2/pilot_checkpoint_receipt.json')['identity']
for k in ['train_images','global_batch','local_microbatch','accumulation','beams','maximum','denominator','baseline','mode','CE_weight','gradient_clipping','optimizer','learning_rate','betas','eps','weight_decay','cache_manifest_sha256','seed','XE_seed','order','precision','TF32']:
    check('matched training recipe '+k,base_ident[k]==full_ident[k])
check('same TEST IDs Full',captions_by_split['TEST_epoch2']=={r['coco_id'] for r in read(full_cache/'test/rerank/decoder_rank0_captions.json')})
check('same TEST raw references Full',read(C/'TEST_epoch2/test_references.json')==read(full_cache/'test/test_references.json'))
base=all_metrics['TEST_epoch2']['metrics'];f=full['TEST']['metrics']
table={'Baseline + SCST':base,'Full + SCST':f['decoder_rank0'],'Full + SCST + rerank':f['clip_object_fixed']}
metrics=['BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi','Recall']
rows=[dict(configuration=k,**{m:v[m]*100 for m in metrics}) for k,v in table.items()]
with (P/'BASELINE_SCST43_V18_TEST_COMPARISON.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
out=dict(status='COMPLETE_AUDITED',source_version='ducanh2403/baseline-ce-seed43-fresh-ce10/18',training_source_version=bind['source_version'],CE_source_version=bind['CE_source_version'],zip_sha256=archive['zip_sha256'],checkpoint_sha256=all_metrics['TEST_epoch2']['checkpoint_sha256'],VALID={k:v for k,v in all_metrics.items() if k.startswith('VALID')},TEST=all_metrics['TEST_epoch2'],comparison=rows,Full_minus_Baseline_points={m:(f['decoder_rank0'][m]-base[m])*100 for m in metrics},Full_source=dict(path=str(full_path),sha256=sha(full_path),version=full['output_version']),checks_count=len(checks),checks=checks,model_or_scorer_executed=False,manuscript_modified=False,limits=['One matched SCST seed, not matched trainable parameter count.','Same training recipe, different implementations and observed Torch builds (Baseline cu130, Full cu128); no claim of bitwise trajectory equivalence.','Prior project TEST exposure retained; no newly independent holdout.','Baseline CE seed43 TEST not present; do not subtract historical seed42 CE TEST to claim a matched SCST gain.','Rerank row is a separate inference component, not the architecture-only comparison.'])
(P/'BASELINE_SCST43_V18_RESULT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print(json.dumps(dict(checks=len(checks),comparison=rows,deltas=out['Full_minus_Baseline_points']),ensure_ascii=False,indent=2))
