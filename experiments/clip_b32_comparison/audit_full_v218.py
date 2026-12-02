"""Audit saved user-run B32 results; no Torch or metric scorer execution."""
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
CACHE=HERE/'full_run1_review_cache'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-9,(a,b)

def audit():
    archive=read(HERE/'FULL_RUN1_ZIP_MANIFEST.json')
    for entry in archive['files']:
        if 'cached_text' in entry:assert sha(HERE/entry['cached_text'])==entry['sha256']
    receipt=read(CACHE/'source_receipt.json')
    assert receipt['sha256']==read(HERE/'FULL_V3_SOURCE_MANIFEST.json')['source_sha256']
    for name,digest in receipt['sha256'].items():assert sha(CACHE/'source'/name)==digest
    result,state,complete,identity,protocol,stage,status=[read(CACHE/n) for n in
        ('result.json','progress.json','training_complete.json','identity.json','protocol.json','stage_summary.json','run_status.json')]
    assert result['status']=='B32_FULL_XE10_COMPLETE' and status['complete']
    assert not any(result[k] or status[k] for k in ('test_used','SCST','reranking'))
    assert (state['epoch'],state['batch_cursor'],state['updates'],state['caption_events'])==(11,0,177110,5667470)
    assert complete['history']==state['history'] and len(state['history'])==10
    assert state['best_epoch']==result['best_epoch']==max(state['history'],key=lambda h:h['CIDEr'])['epoch']==9
    assert (identity['seed'],identity['epochs'],identity['global_batch'],identity['dropout'])==(42,10,32,.2)
    assert not identity['sharing'] and protocol['semantic'] and not protocol['resume_root']
    assert identity['stage_files']==stage['files_sha256']
    assert not stage['test_features_used'] and not stage['feature_arrays_staged']
    assert (stage['train_images'],stage['valid_images'])==(113287,5000)
    assert identity['feature_profile']['patches']==49 and identity['feature_profile']['cls_removed']
    pinned=read(HERE/'B32_REVIEWED_CACHE.json')
    for actual,spec in zip(identity['raw_sources'],pinned['files']):
        assert all(actual[k]==spec[k] for k in ('path','bytes','shape','dtype'))
        assert actual['model_identity_basis']=='user declaration + reviewed snapshot fingerprints'
        assert not actual['encoder_independently_verified']
    for rank in (0,1):
        contract=read(CACHE/f'full_contract_rank{rank}.json')
        assert all(contract[k] for k in ('passed','common_initialization_equal','text_cache_unchanged_B16'))
        assert not contract['trained_checkpoint_loaded'] and contract['trainable_parameters']==53183736
        assert (contract['decoder_layers'],contract['dropout'],contract['visual_patches'])==(3,.2,49)
        pre=read(CACHE/f'preflight_rank{rank}.json')
        assert all(pre[k] for k in ('passed','causal','ordinary_DDP_gradient_parity','beam_score_rescore','forced20token_decode'))
        assert pre['initial_tensor_sha256']==identity['initial_sha256'] and pre['discarded_benchmark_updates']==64
        runtime=read(CACHE/f'accelerate_runtime_rank{rank}.json')
        assert (runtime['processes'],runtime['precision'],runtime['accumulation'])==(2,'no',1)
    parity=read(CACHE/'full_parity.json')
    assert [p['case'] for p in parity]==['first32','tail27']
    assert all(p['passed'] and all(x['passed'] for x in p['gradient_diagnostics'].values()) for p in parity)
    assert sha(CACHE/'training.jsonl')==read(CACHE/'checkpoint_receipt.json')['training_log_sha256']
    log=[json.loads(line) for line in (CACHE/'training.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(log)==1780 and log[-1]['updates']==177110
    assert all(a['updates']<b['updates'] for a,b in zip(log,log[1:]))
    for row in log:
        assert all(math.isfinite(row[k]) for k in ('NLL','lr','grad_norm','seconds'))
        assert row['updates']==(row['epoch']-1)*17711+row['batch_cursor']
        assert row['caption_events']==(row['epoch']-1)*566747+min(row['batch_cursor']*32,566747)
    valid_ids=None;history=[]
    for h in state['history']:
        folder=CACHE/'evaluations'/f"epoch_{h['epoch']:02d}"
        for name,digest in h['files_sha256'].items():assert sha(folder/name)==digest
        rows=read(folder/'val_rank0.json')+read(folder/'val_rank1.json');ids={r['coco_id'] for r in rows}
        assert len(rows)==len(ids)==5000
        if valid_ids is None:valid_ids=ids
        assert ids==valid_ids and all(r['ids'][0]==1 and math.isfinite(r['score']) for r in rows)
        per=read(folder/'cider_per_image.json');assert len(per)==5000 and {r['coco_id'] for r in per}==ids
        close(sum(r['CIDEr'] for r in per)/5000,h['CIDEr'])
        workers=[read(folder/f'worker{rank}.json') for rank in (0,1)]
        close(sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers),h['NLL'])
        close(sum(len(r['caption'].split()) for r in rows)/5000,h['mean_words'])
        history.append(dict(epoch=h['epoch'],CIDEr100=h['CIDEr']*100,NLL=h['NLL'],TRAIN_online_NLL=h['TRAIN_online_NLL']))
    for epoch in (9,10):
        folder=CACHE/'quality'/f'epoch_{epoch:02d}';chair=read(folder/'chair_output.json');sentences=chair['sentences']
        rows=read(CACHE/'evaluations'/f'epoch_{epoch:02d}'/'val_rank0.json')+read(CACHE/'evaluations'/f'epoch_{epoch:02d}'/'val_rank1.json')
        mapping={r['coco_id']:r['caption'] for r in rows}
        assert len(sentences)==5000 and {r['image_id'] for r in sentences}==valid_ids
        assert all(s['caption']==mapping[s['image_id']] for s in sentences)
        assert {r['image_id']:r['caption'] for r in read(folder/'chair_input.json')}==mapping
        counts=dict(images=5000,hallucinated_captions=sum(bool(s['mscoco_hallucinated_words']) for s in sentences),
            hallucinated_mentions=sum(len(s['mscoco_hallucinated_words']) for s in sentences),object_mentions=sum(len(s['mscoco_generated_words']) for s in sentences),
            recalled_unique=sum(len(set(s['mscoco_generated_words'])&set(s['mscoco_gt_words'])) for s in sentences),reference_unique=sum(len(set(s['mscoco_gt_words'])) for s in sentences))
        metric=result['metrics_by_epoch'][str(epoch)];assert counts==metric['counts']
        for key,a,b in [('CHAIRs',counts['hallucinated_captions'],5000),('CHAIRi',counts['hallucinated_mentions'],counts['object_mentions']),('Recall',counts['recalled_unique'],counts['reference_unique'])]:
            close(a/b,metric[key]);close(metric[key],chair['overall_metrics'][key])
        assert read(folder/'result.json')==metric
        close(sum(r['CIDEr'] for r in read(folder/'cider_per_image.json'))/5000,metric['CIDEr'])
    assert result['receipts']['best_receipt.json']==read(CACHE/'best_receipt.json')
    assert result['receipts']['checkpoint_receipt.json']==read(CACHE/'checkpoint_receipt.json')
    assert result['receipts']['best_receipt.json']['sha256']!=result['receipts']['checkpoint_receipt.json']['sha256']
    baseline=read(HERE/'BASELINE_V261_RESULT.json');base=baseline['result']['metrics_by_epoch']['10']
    base_cache=HERE/'baseline_v3_run1_review_cache';base_identity=read(base_cache/'identity.json')
    old_rows=read(base_cache/'evaluations/epoch_10/val_rank0.json')+read(base_cache/'evaluations/epoch_10/val_rank1.json')
    assert {r['coco_id'] for r in old_rows}==valid_ids
    assert identity['raw_sources']==base_identity['raw_sources'] and identity['feature_profile']==base_identity['feature_profile']
    assert identity['software']==base_identity['software']
    common=read(base_cache/'baseline_contract_rank0.json')['common_initial_sha256']
    assert all(read(CACHE/f'full_contract_rank{rank}.json')['common_initial_sha256']==common for rank in (0,1))
    for key in ('global_batch','epochs','lr','dropout','seed','framework','sharing','sampler'):
        assert identity[key]==base_identity[key],key
    for name in ('sequences.npy','ids.npy','validation_references.json','caption_image.npy','locations.npy','vocabulary.json'):
        assert identity['stage_files'][name]==base_identity['stage_files'][name],name
    base_log=[json.loads(line) for line in (base_cache/'training.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(base_log)==len(log)
    assert all((a['updates'],a['caption_events'],a['lr'])==(b['updates'],b['caption_events'],b['lr']) for a,b in zip(log,base_log))
    semantic=read(CACHE/'semantic_stage.json')
    assert semantic['TRAIN_VALID_only'] and not semantic['test_used'] and semantic['text_model']=='openai/clip-vit-base-patch16'
    assert all(identity['stage_files'][n]==digest for n,digest in semantic['files_sha256'].items())
    metric=result['metrics_by_epoch']['9']
    report=dict(source='ducanh3/notebook7bc83c4c76/218',source_basis='User confirmed notebook7bc83c4c76 v218; owner carried forward from established notebook URL',
        zip_sha256=archive['zip_sha256'],result=result,history=history,
        audit=dict(zip_files=len(archive['files']),source_payloads=len(receipt['sha256']),training_log_rows=len(log),
            epoch_caption_rows=50000,CHAIR_captions=10000,source_SHA_pass=True,epoch_file_SHA_pass=True,CIDEr_means_pass=True,
            NLL_counts_pass=True,CHAIR_counts_pass=True,DDP_preflight_pass=True,same_VALID_cohort_pass=True,
            same_visual_snapshot_common_initialization_and_training_recipe_pass=True,LR_update_event_sequence_equal=True,
            checkpoint_binary_loaded=False,local_model_or_scorer_run=False),
        timing=dict(worker_seconds=complete['worker_seconds'],scope='Worker includes training and periodic VALID; excludes setup and final quality scoring. Not billing/end-to-end.',
            metadata_prepare_seconds=stage['seconds'],semantic_prepare_seconds=semantic['seconds'],baseline_worker_seconds=baseline['timing']['worker_seconds']),
        comparison=dict(split='same VALID5000; same maxVALID CIDEr checkpoint-selection rule',baseline_source=baseline['source'],baseline_best=base,full_best=metric,
            full_minus_baseline_points={k:100*(metric[k]-base[k]) for k in ('CIDEr','BLEU_1','BLEU_4','ROUGE_L','CHAIRs','CHAIRi','Recall')},
            CHAIRs_relative_reduction=(base['CHAIRs']-metric['CHAIRs'])/base['CHAIRs'],
            CHAIRi_relative_reduction=(base['CHAIRi']-metric['CHAIRi'])/base['CHAIRi'],
            word_length_relative_change=metric['mean_words']/base['mean_words']-1,
            baseline_parameters=29553424,full_parameters=53183736,
            same_epoch9_CIDEr_baseline=baseline['history'][8]['CIDEr100'],same_epoch9_CIDEr_full=metric['CIDEr']*100,
            limitations=['One seed; reused VALID; not a significance or unseen TEST result.',
                'Baseline best10 versus Full best9 under the same predetermined selection rule.',
                'Baseline-to-Full comparison evaluates M2+M3 jointly and changes trainable capacity; not isolated M3.',
                'Shorter Full captions may affect hallucination; object Recall and total object mentions also reported.',
                'CHAIR object labels are evaluator outputs, not human-verified action/relation correctness.',
                'Visual model identity remains user declared; H5 producer revision/preprocessing unverified.',
                'Cached text audit; binary checkpoint, stage arrays and models not loaded locally.']))
    (HERE/'FULL_V218_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('result','history')},ensure_ascii=False,indent=2))

if __name__=='__main__':audit()
