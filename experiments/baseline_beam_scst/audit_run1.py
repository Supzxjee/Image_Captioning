"""Audit user-run text/count receipts only; no Torch, inference or metric scorers."""
import ast
import hashlib
import json
import math
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=ROOT/'tmp/review_cache/baseline_parallel3_v188_beam_scst2_run1/archive_text.json'


def run():
    cache=json.loads(CACHE.read_text(encoding='utf-8'))
    texts=cache['texts'];inventory={r['name']:r for r in cache['inventory']};checks=[]
    def check(value,name):
        if not value:raise AssertionError(name)
        checks.append(name)
    def read(name):return json.loads(texts[name])
    def local(path):return json.loads((ROOT/path).read_text(encoding='utf-8'))
    def close(a,b):return math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12)
    manifest=local('experiments/baseline_beam_scst/SOURCE_MANIFEST.json')
    expected=manifest['source_sha256']
    check(len(inventory)==len(cache['inventory'])==162,'162 unique ZIP text members')
    for name,value in texts.items():
        check(hashlib.sha256(value.encode()).hexdigest()==inventory[name]['sha256'],'cached text integrity: '+name)
    check(read('source_receipt.json')['sha256']==expected,'all40 packaged source locks match prepared notebook')
    for name,digest in expected.items():
        check(inventory['source/'+name]['sha256']==digest,'trusted packaged source: '+name)
    source=read('checkpoint_source.json');sha=manifest['checkpoint_sha256']
    check((source['version'],source['sha256'],source['seed'],source['epoch'])==
          ('ducanh3/notebook7bc83c4c76/188',sha,42,9),'exact CE188 baseline42 best9 provenance')
    identity=read('identity_rank0.json')
    check(read('identity_rank1.json')==identity,'two ranks same training identity')
    wanted=dict(method='baseline_parallel3_beam_scst_two_epochs_v1',epochs=2,source_sha256=sha,
        train_images=113287,global_batch=32,local_microbatch=4,accumulation=4,beams=5,maximum=20,
        denominator=20,baseline='image_mean_of_five_beam_rewards',mode='train',CE_weight=0,
        gradient_clipping=False,optimizer='Adam',learning_rate=4e-6,betas=[.9,.99],eps=1e-8,
        weight_decay=0,seed=4242,XE_seed=42,precision='FP32',TF32=False,source_hashes=expected)
    check(all(identity[k]==v for k,v in wanted.items()),'baseline exact prelocked SCST recipe')
    scope={};exec(compile(texts['source/contracts.py'],'<SHA verified metadata contract>','exec'),scope)
    endpoints={}
    for epoch in (1,2):
        receipt=read(f'epoch{epoch}/pilot_checkpoint_receipt.json')
        scope['validate_resume'](receipt,identity)
        check((receipt['epoch'],receipt['cursor_images'],receipt['updates'])==(epoch,113287,epoch*3541),'complete endpoint'+str(epoch))
        endpoints[str(epoch)]=receipt
    latest=read('checkpoint_receipt.json');scope['validate_resume'](latest,identity)
    check(latest['updates']==7082 and latest['cursor_images']==113287 and latest['complete_epoch'],'latest full optimizer checkpoint endpoint')
    for rank in (0,1):
        guard=read(f'beam_preflight_rank{rank}.json')
        check(guard['passed'] and all(guard['mechanism'].values()) and guard['real_eval_paths_match'],'beam/loss/autograd/tail preflight rank'+str(rank))
        check(guard['trainable_parameters']==29553424 and guard['discarded_optimizer_steps']==6
            and guard['actual_tail7_update'] and not guard['training_initializes_from_discarded_guard'],'baseline size/discarded preflight'+str(rank))
        check(guard['real_gradient_groups_checked']==['core.project','core.embedding','core.decoder','core.head'],'no semantic gradient group'+str(rank))
    log=[json.loads(s) for s in texts['training.jsonl'].splitlines()]
    check([r['updates'] for r in log]==sorted(set(range(25,7083,25))|{3541,7082}),'complete two-epoch log schedule')
    for row in log:
        epoch=1 if row['updates']<=3541 else 2
        check(row['epoch']==epoch and row['cursor_images']==min((row['updates']-(epoch-1)*3541)*32,113287),'epoch/cursor log '+str(row['updates']))
        check(row['last_real_images']==(7 if row['updates'] in (3541,7082) else 32),'tail/globalbatch '+str(row['updates']))
        check(all(math.isfinite(v) for v in row.values() if isinstance(v,(int,float))),'finite log '+str(row['updates']))
    complete=read('training_complete.json');result=read('result.json');status=read('run_status.json')
    check(complete==result['training'] and complete['complete'] and complete['epochs']==2
        and complete['updates']==7082 and complete['cumulative_image_events']==226574
        and not complete['test_used'] and not complete['reranking'],'complete TRAIN-only two epochs')
    check(status['complete'] and status['test_started'] and not status['reranking']
        and result['status']=='BASELINE_BEAM_SCST2_VALID_TEST_COMPLETE','all requested phases complete; terminal phase label remains TEST_CPU_metrics by runner design')
    cfg=read('protocol.json');cache_receipt=read('full_epoch_cache.json')
    check(not cfg['resume_root'] and cfg['checkpoint_root']==source['path'],'fresh baseline SCST from exact CE; no resume')
    check(cache_receipt['train_images']==113287 and cache_receipt['valid_images']==5000
        and not cache_receipt['test_used'] and not cache_receipt['patch_copies'],'sealed full cached TRAIN/VALID')
    check(cache_receipt['cache_manifest_sha256']==identity['cache_manifest_sha256'],'cache manifest identity')
    binding=read('baseline_cache_binding.json')
    check(binding['baseline_checkpoint_sha256']==sha and not binding['feature_reward_reference_bytes_changed']
        and not binding['semantic_arrays_used_by_model'],'visual-only unchanged cached inputs')
    check(inventory['vocabulary.json']['sha256']==identity['vocabulary_sha256']==read('source/SMOKE_SOURCE.json')['vocabulary_sha256'],'common TRAIN vocabulary sealed')
    # Execute only the already-sealed pure string helper, never import its Torch module.
    tree=ast.parse(texts['source/patch_beam.py'])
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='text_from_ids')
    string_scope={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<pure token text helper>','exec'),string_scope)
    words=read('vocabulary.json');splits={};counts={};metrics={}
    for phase,epoch,split in (('VALID_epoch1',1,'val'),('VALID_epoch2',2,'val'),('TEST_epoch2',2,'test')):
        prefix=phase+'/'
        lock=read(prefix+'test_lock.json');ids=lock['expected_test_ids'];splits[phase]=ids
        check(len(ids)==len(set(ids))==5000 and ids==sorted(ids) and lock['split']==split,'locked split '+phase)
        check(lock['checkpoint_sha256']==sha and lock['source_version']==source['version'] and lock['seed']==42,'baseline CE staging lineage '+phase)
        endpoint=read(prefix+'pilot_checkpoint_receipt.json')
        check(endpoint==endpoints[str(epoch)],'evaluated fixed SCST endpoint '+phase)
        seal=read(prefix+'scoring_lock.json')
        check(seal['checkpoint_sha256']==endpoint['sha256'],'score binds evaluated endpoint '+phase)
        for name,digest in seal['files_sha256'].items():
            check(inventory[prefix+name]['sha256']==digest,'scoring input seal '+prefix+name)
        stage=read(prefix+'stage_receipt.json')
        check(lock['stage_receipt_sha256']==inventory[prefix+'stage_receipt.json']['sha256'],'stage seal '+phase)
        for name,digest in stage['output_files_sha256'].items():
            check(inventory[prefix+name]['sha256']==digest,'stage output '+prefix+name)
        rows=read(prefix+'captions.json');by_id={r['coco_id']:r for r in rows}
        check([r['coco_id'] for r in rows]==ids and len(by_id)==5000,'5000 sorted captions '+phase)
        refs=read(prefix+'test_references.json')
        check({r['coco_id'] for r in refs}==set(ids) and all(len(r['references'])>=5 for r in refs),'complete references '+phase)
        workers=[];partition=[]
        for rank in (0,1):
            worker=read(prefix+f'worker{rank}.json');workers.append(worker)
            check(worker['complete'] and worker['images']==2500 and worker['first_GPU_beam_path_check_passed']
                and not worker['training'] and worker['checkpoint_sha256']==endpoint['sha256'],'worker endpoint/beam checks '+phase+str(rank))
            raw=read(prefix+f'captions_rank{rank}.json');beams=read(prefix+f'beams_rank{rank}.json')
            partition.extend(raw)
            check(worker['caption_sha256']==inventory[prefix+f'captions_rank{rank}.json']['sha256']
                and worker['beams_sha256']==inventory[prefix+f'beams_rank{rank}.json']['sha256'],'worker output SHA '+phase+str(rank))
            check([r['coco_id'] for r in raw]==ids[rank::2]==[r['coco_id'] for r in beams],'rank ID partition '+phase+str(rank))
            for beam,top in zip(beams,raw):
                candidates=beam['candidates']
                check(len(candidates)==5 and candidates[0]==dict(ids=top['ids'],caption=top['caption'],logprob=top['score'])
                    and all(math.isfinite(c['logprob']) for c in candidates)
                    and [c['logprob'] for c in candidates]==sorted((c['logprob'] for c in candidates),reverse=True)
                    and all(c['caption']==string_scope['text_from_ids'](c['ids'],words) for c in candidates),
                    'beam/top1/token agreement '+phase+':'+str(beam['coco_id']))
        check(sorted(partition,key=lambda r:r['coco_id'])==rows,'complete worker merge '+phase)
        point={}
        for mode in ('basic','chair')+(('meteor','spice') if split=='test' else ()):
            block=read(prefix+mode+'.json')
            check(block['images']==5000 and block['input_sha256']==seal['files_sha256'],'metric input seal '+phase+mode)
            point.update(block['metrics'])
        point['NLL']=sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers)
        saved=read(prefix+'result.json')['metrics']
        check(set(saved)==set(point) and all(close(v,saved[k]) for k,v in point.items()),'assembled saved metrics/NLL '+phase)
        metrics[phase]=point
        cider=read(prefix+'cider_per_image.json')
        check({r['coco_id'] for r in cider}==set(ids) and len(cider)==5000
            and close(sum(r['CIDEr'] for r in cider)/5000,point['CIDEr']),'CIDEr saved per-image aggregation '+phase)
        chair=read(prefix+'chair_output.json');sentences=chair['sentences']
        check(len(sentences)==5000 and {r['image_id'] for r in sentences}==set(ids)
            and all(by_id[r['image_id']]['caption']==r['caption'] for r in sentences),'CHAIR same captions '+phase)
        count=dict(images=5000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in sentences),
            hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in sentences),
            object_mentions=sum(len(r['mscoco_generated_words']) for r in sentences),
            recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in sentences),
            reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in sentences))
        check(count==read(prefix+'chair_counts.json'),'independent CHAIR integer counts '+phase)
        for key,value in dict(CHAIRs=count['hallucinated_captions']/5000,CHAIRi=count['hallucinated_mentions']/count['object_mentions'],Recall=count['recalled_unique']/count['reference_unique']).items():
            check(close(value,point[key]),'CHAIR/Recall micro-ratio '+phase+key)
        counts[phase]=count
    check(splits['VALID_epoch1']==splits['VALID_epoch2'] and not set(splits['VALID_epoch1'])&set(splits['TEST_epoch2']),'same VALID endpoints; TEST disjoint')
    test=read('TEST_epoch2/result.json')
    for mode in ('meteor','spice'):
        values=read('TEST_epoch2/'+mode+'_per_image.json')
        check(len(values)==5000 and {r['coco_id'] for r in values}==set(splits['TEST_epoch2'])
            and all(math.isfinite(r['score']) for r in values),'complete per-image '+mode)
        if mode=='spice':check(close(sum(r['score'] for r in values)/5000,test['metrics']['SPICE']),'SPICE saved per-image mean')
    check(test==result['TEST'] and not test['matched_full_seed'] and not test['reranking'],'result and acknowledged cross-seed comparison')
    full=local('experiments/beam_scst_epoch2/RUN1_RESULT.json');ce=local('experiments/matched_visual_baseline/TEST_RESULT.json')
    froot=ROOT/'experiments/beam_scst_epoch2/run1_review_cache/test'
    for name in ('test_references.json',):
        digest=hashlib.sha256((froot/name).read_bytes()).hexdigest()
        check(digest==inventory['TEST_epoch2/'+name]['sha256'],'Full202 exact TEST reference bytes '+name)
    for name in ('test_references.json','reference_ptb.json'):
        path=ROOT/'experiments/matched_visual_baseline/test_review_cache'/name
        check(hashlib.sha256(path.read_bytes()).hexdigest()==inventory['TEST_epoch2/'+name]['sha256'],
            'same baseline CE raw/tokenized references '+name)
    env=read('TEST_epoch2/environment.json');full_env=json.loads((froot/'environment.json').read_text())
    for key in ('pycocoevalcap','java_archive_sha256','corenlp_archive_sha256','evaluator_files'):
        check(env[key]==full_env[key]==ce['environment'][key],'same baseline CE/Full evaluation asset '+key)
    baseline=test['metrics'];full_metrics=full['TEST']['metrics']['decoder_rank0'];keys=list(baseline)
    comparison=dict(baseline_CE=ce['metrics'],baseline_SCST2=baseline,Full_SCST2=full_metrics,
        Full_SCST2_rerank=full['TEST']['metrics']['clip_object_fixed'],
        Full_minus_baseline_SCST_points={k:100*(full_metrics[k]-baseline[k]) for k in keys if k!='NLL'},
        baseline_SCST_minus_CE_points={k:100*(baseline[k]-ce['metrics'][k]) for k in keys if k!='NLL'},
        matched_seed=False,matched_total_parameters=False,no_statistical_significance_claim=True)
    report=dict(status='BASELINE_BEAM_SCST2_RUN1_COMPLETE_AUDITED',date='2026-12-01',
        output_version_user_reported=209,output_owner_slug_explicitly_confirmed=False,
        archive_sha256=cache['archive_sha256'],CE_source=source,endpoints=endpoints,
        full_checkpoint_sha256=latest['sha256'],training=complete,VALID=result['VALID'],TEST=test,
        comparison=comparison,checks=dict(passed=len(checks),
            groups={prefix:sum(s.startswith(prefix) for s in checks) for prefix in
                ('cached text integrity','trusted packaged source','epoch/cursor log','tail/globalbatch',
                 'finite log','beam/top1/token agreement','scoring input seal','stage output')},
            replay_script='experiments/baseline_beam_scst/audit_run1.py'),
        verification=dict(archive_files=len(inventory),source_SHA_files=len(expected),training_log_rows=len(log),
            baseline_parameters=29553424,VALID_TEST_5000_disjoint=True,beam_candidates_per_phase=25000,
            same_TEST_reference_bytes_and_evaluator_assets_as_Full=True,saved_counts_means_NLL_verified=True,
            local_model_Torch_scorer_execution=False,binary_weights_and_full_feature_data_present=False),
        timing=dict(two_epoch_worker_seconds=complete['seconds'],two_epoch_worker_hours=complete['seconds']/3600,
            TEST_decode_worker_max_seconds=max(read(f'TEST_epoch2/worker{rank}.json')['seconds'] for rank in (0,1)),
            excludes_setup_evaluation_and_quota_billing=True),
        limits=['Baseline42 vs Full43, different CE checkpoints and53.18M vs29.55Mparameters; not isolated semantic causality.',
            'One baseline SCST run and previously reused TEST; no matched multi-seed/significance claim.',
            'SCST improves CIDEr but worsens CHAIR relative to same baseline CE; Full SCST has the same tradeoff.',
            'CHAIR object-category flags are not human-confirmed action/relation/attribute correctness.',
            'Binary/Adam/RNG restoration and frozen-cache content are runtime receipts, not locally loaded or rehashed.',
            'Terminal phase label remains TEST_CPU_metrics despite complete=True; fixed code behavior, not a failed run.'],
        recommendation='Retain this same-recipe baseline control and write the paper with observed system-level gains and explicit seed/capacity limits. No automatic epoch3/rerank/new seed.')
    assert 'torch' not in sys.modules and 'pycocoevalcap' not in sys.modules
    (HERE/'RUN1_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (HERE/'RUN1_ZIP_MANIFEST.json').write_text(json.dumps({k:cache[k] for k in ('archive','archive_sha256','inventory')},indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],checks=len(checks),comparison=comparison,timing=report['timing']),indent=2))


if __name__=='__main__':run()
