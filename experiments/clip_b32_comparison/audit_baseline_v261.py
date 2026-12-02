"""Audit saved user-run B32 results; no Torch or metric scorer execution."""
import hashlib
import json
import math
from pathlib import Path

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
CACHE=HERE/'baseline_v3_run1_review_cache'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def close(a,b):assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-9,(a,b)

def audit():
    archive=read(HERE/'BASELINE_V3_RUN1_ZIP_MANIFEST.json')
    for entry in archive['files']:
        if 'cached_text' in entry:assert sha(HERE/entry['cached_text'])==entry['sha256']
    receipt=read(CACHE/'source_receipt.json')
    assert receipt['sha256']==read(HERE/'BASELINE_V3_SOURCE_MANIFEST.json')['source_sha256']
    for name,digest in receipt['sha256'].items():assert sha(CACHE/'source'/name)==digest
    result,state,complete,identity,protocol,stage,status=[read(CACHE/n) for n in
        ('result.json','progress.json','training_complete.json','identity.json','protocol.json','stage_summary.json','run_status.json')]
    assert result['status']=='B32_BASELINE_XE10_COMPLETE' and status['complete']
    assert not any(result[k] or status[k] for k in ('test_used','SCST','reranking'))
    assert (state['epoch'],state['batch_cursor'],state['updates'],state['caption_events'])==(11,0,177110,5667470)
    assert complete['history']==state['history'] and len(state['history'])==10
    assert state['best_epoch']==result['best_epoch']==max(state['history'],key=lambda h:h['CIDEr'])['epoch']==10
    assert (identity['seed'],identity['epochs'],identity['global_batch'],identity['dropout'],identity['decoder_layers'])==(42,10,32,.2,3)
    assert not identity['sharing'] and not identity['semantic_conditioning'] and not protocol['semantic'] and not protocol['resume_root']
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
        contract=read(CACHE/f'baseline_contract_rank{rank}.json')
        assert contract==result['baseline_contract']
        assert all(contract[k] for k in ('passed','common_initialization_equal','decoder_implementation_equal','two_streams_equal_projected_visual','prompt_ignored'))
        assert not contract['trained_checkpoint_loaded'] and contract['baseline_trainable_parameters']==29553424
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
    folder=CACHE/'quality/epoch_10';chair=read(folder/'chair_output.json');sentences=chair['sentences']
    rows=read(CACHE/'evaluations/epoch_10/val_rank0.json')+read(CACHE/'evaluations/epoch_10/val_rank1.json')
    mapping={r['coco_id']:r['caption'] for r in rows}
    assert len(sentences)==5000 and {r['image_id'] for r in sentences}==valid_ids
    assert all(s['caption']==mapping[s['image_id']] for s in sentences)
    assert {r['image_id']:r['caption'] for r in read(folder/'chair_input.json')}==mapping
    counts=dict(images=5000,hallucinated_captions=sum(bool(s['mscoco_hallucinated_words']) for s in sentences),
        hallucinated_mentions=sum(len(s['mscoco_hallucinated_words']) for s in sentences),object_mentions=sum(len(s['mscoco_generated_words']) for s in sentences),
        recalled_unique=sum(len(set(s['mscoco_generated_words'])&set(s['mscoco_gt_words'])) for s in sentences),reference_unique=sum(len(set(s['mscoco_gt_words'])) for s in sentences))
    metric=result['metrics_by_epoch']['10'];assert counts==metric['counts']
    for key,a,b in [('CHAIRs',counts['hallucinated_captions'],5000),('CHAIRi',counts['hallucinated_mentions'],counts['object_mentions']),('Recall',counts['recalled_unique'],counts['reference_unique'])]:
        close(a/b,metric[key]);close(metric[key],chair['overall_metrics'][key])
    assert read(folder/'result.json')==metric
    close(sum(r['CIDEr'] for r in read(folder/'cider_per_image.json'))/5000,metric['CIDEr'])
    assert result['receipts']['best_receipt.json']==read(CACHE/'best_receipt.json')
    assert result['receipts']['checkpoint_receipt.json']==read(CACHE/'checkpoint_receipt.json')
    assert result['receipts']['best_receipt.json']['sha256']==result['receipts']['checkpoint_receipt.json']['sha256']
    b16=read(REPO/'experiments/matched_visual_baseline/RESULT.json');old=b16['metrics_by_epoch'][str(b16['best_epoch'])]
    old_cache=REPO/'experiments/matched_visual_baseline/review_cache'
    old_rows=read(old_cache/'evaluations/epoch_09/val_rank0.json')+read(old_cache/'evaluations/epoch_09/val_rank1.json')
    assert {r['coco_id'] for r in old_rows}==valid_ids
    old_identity=read(old_cache/'identity.json')
    report=dict(source='ducanh2403/2-vi-cai-kia-qua-nhieu/261',source_corrections='User corrected 251, then61, finally261; latest retained',
        zip_sha256=archive['zip_sha256'],result=result,history=history,
        audit=dict(zip_files=len(archive['files']),source_payloads=len(receipt['sha256']),training_log_rows=len(log),
                   epoch_caption_rows=50000,CHAIR_captions=5000,source_SHA_pass=True,epoch_file_SHA_pass=True,CIDEr_means_pass=True,
                   NLL_counts_pass=True,CHAIR_counts_pass=True,DDP_preflight_pass=True,checkpoint_binary_loaded=False,local_model_or_scorer_run=False),
        timing=dict(worker_seconds=complete['worker_seconds'],scope='Worker includes training and periodic VALID; excludes setup and final quality scoring. Not billing/end-to-end.',
                    metadata_prepare_seconds=stage['seconds']),
        comparison=dict(split='same VALID5000',B16_best=old,B32_best=metric,
            B32_minus_B16_points={k:100*(metric[k]-old[k]) for k in ('CIDEr','BLEU_1','BLEU_4','ROUGE_L','CHAIRs','CHAIRi','Recall')},
            initial_tensor_sha_equal=identity['initial_sha256']==old_identity['initial_sha256'],software_equal=identity['software']==old_identity['software'],
            B16_worker_seconds=b16['timing']['worker_seconds'],
            limitations=['One seed; selected best epochs differ (B16 9, B32 10). No statistical claim.',
                         'Producer/preprocessing precision and visual token count differ; not isolated patch-size causality.',
                         'VALID reused for development/selection; TEST not measured.',
                         'CHAIR flags reflect evaluator categories, not human-confirmed hallucination.']))
    (HERE/'BASELINE_V261_RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('result','history')},ensure_ascii=False,indent=2))

if __name__=='__main__':audit()
