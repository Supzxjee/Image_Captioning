"""Audit cached text and saved metric arithmetic only; no models/scorers."""
import json,math,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    build=read(P/'BUILD.json');out={};checks=[]
    def check(n,ok):
        if not ok:raise AssertionError(n)
        checks.append(n)
    def close(a,b):return math.isfinite(a) and abs(a-b)<1e-10
    for arm,kind,version in [('baseline43','BASELINE','ducanh2403/baseline-ce-seed43-fresh-ce10/3'),('m2_43','M2','ducanh3/notebook7bc83c4c76/231')]:
        c=P/(arm+'_review_cache');manifest=read(c/'ARCHIVE_MANIFEST.json');expected=build[f'{kind}_CE_SEED43_RUN1_2GPU.ipynb']['payload_sha256']
        for f in manifest['files']:check(arm+' zipcache '+f['name'],sha(c/f['name'])==f['sha256'])
        source=read(c/'source_receipt.json');check(arm+' expected source map',source['sha256']==expected)
        for name,h in expected.items():check(arm+' embedded '+name,sha(c/'source'/name)==h)
        state=read(c/'progress.json');identity=read(c/'identity.json');status=read(c/'run_status.json');latest=read(c/'checkpoint_receipt.json');best=read(c/'best_receipt.json')
        check(arm+' identity',identity['seed']==43 and identity['source']==source and identity['global_batch']==32 and identity['epochs']==10 and identity['decoder_layers']==3 and identity['dropout']==.2 and not identity['sharing'] and identity['sampler']=='image_grouped_43_plus_epoch')
        check(arm+' no heldout training',not identity['test_used'] and not status['test_used'] and not status['SCST'] and not status['reranking'])
        stage=read(c/'stage_summary.json');check(arm+' stage',stage['train_images']==113287 and stage['valid_images']==5000 and not stage['test_features_used'] and identity['stage_files']==stage['files_sha256'])
        history=state['history'];check(arm+' best by VALID',best['epoch']==state['best_epoch']==max(history,key=lambda x:x['CIDEr'])['epoch'] and best['CIDEr']==state['best_CIDEr'])
        check(arm+' cursor',state['updates']==(state['epoch']-1)*17711+state['batch_cursor'] and latest['updates']==state['updates'])
        check(arm+' training log seal',sha(c/'training.jsonl')==latest['training_log_sha256'])
        logs=[json.loads(l) for l in (c/'training.jsonl').read_text().splitlines()]
        check(arm+' training finite/monotone',all(math.isfinite(r[k]) for r in logs for k in ['NLL','lr','grad_norm','seconds']) and all(a['updates']<b['updates'] for a,b in zip(logs,logs[1:])))
        for rank in (0,1):
            guard=read(c/f'preflight_rank{rank}.json');runtime=read(c/f'accelerate_runtime_rank{rank}.json')
            check(arm+' GPU guards '+str(rank),all(guard[k] for k in ['passed','causal','ordinary_DDP_gradient_parity','beam_score_rescore']) and guard['initial_tensor_sha256']==identity['initial_sha256'] and runtime['processes']==2 and runtime['precision']=='no')
        valid_ids=None
        for h in history:
            folder=c/'evaluations'/f"epoch_{h['epoch']:02d}"
            for name,digest in h['files_sha256'].items():check(arm+' eval seal '+str(h['epoch'])+name,sha(folder/name)==digest)
            rows=read(folder/'val_rank0.json')+read(folder/'val_rank1.json');ids={r['coco_id'] for r in rows}
            if valid_ids is None:valid_ids=ids
            scores=read(folder/'cider_per_image.json');workers=[read(folder/f'worker{r}.json') for r in (0,1)]
            check(arm+' VALID5000 '+str(h['epoch']),len(rows)==len(ids)==5000 and ids==valid_ids and {r['coco_id'] for r in scores}==ids and len(scores)==5000)
            check(arm+' metrics '+str(h['epoch']),close(sum(r['CIDEr'] for r in scores)/5000,h['CIDEr']) and close(sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers),h['NLL']) and close(sum(len(r['caption'].split()) for r in rows)/5000,h['mean_words']))
        record=dict(source_version=version,zip_sha256=manifest['zip_sha256'],complete=status['complete'],progress={k:state[k] for k in ['epoch','batch_cursor','updates','caption_events','best_epoch','best_CIDEr']},latest=latest,best=best,history=history,remaining_updates=177110-state['updates'],caption_rows_checked=5000*len(history),source_files_checked=len(expected),binaries_in_review=False,model_or_scorer_run_locally=False)
        if arm=='baseline43':
            result=read(c/'result.json');check('baseline43 CE10',status['complete'] and len(history)==10 and state['updates']==177110 and state['caption_events']==5667470)
            for epoch,m in result['metrics_by_epoch'].items():
                q=c/'quality'/f'epoch_{int(epoch):02d}';sent=read(q/'chair_output.json')['sentences'];f=c/'evaluations'/f'epoch_{int(epoch):02d}';caps={r['coco_id']:r['caption'] for r in read(f/'val_rank0.json')+read(f/'val_rank1.json')}
                check('baseline43 CHAIR caption '+epoch,len(sent)==5000 and {r['image_id'] for r in sent}==valid_ids and all(r['caption']==caps[r['image_id']] for r in sent))
                counts=dict(images=5000,hallucinated_captions=sum(bool(r['mscoco_hallucinated_words']) for r in sent),hallucinated_mentions=sum(len(r['mscoco_hallucinated_words']) for r in sent),object_mentions=sum(len(r['mscoco_generated_words']) for r in sent),recalled_unique=sum(len(set(r['mscoco_generated_words'])&set(r['mscoco_gt_words'])) for r in sent),reference_unique=sum(len(set(r['mscoco_gt_words'])) for r in sent))
                check('baseline43 CHAIR counts '+epoch,counts==m['counts'] and close(counts['hallucinated_captions']/5000,m['CHAIRs']) and close(counts['hallucinated_mentions']/counts['object_mentions'],m['CHAIRi']) and close(counts['recalled_unique']/counts['reference_unique'],m['Recall']))
            record.update(metrics=result['metrics_by_epoch'],worker_seconds=read(c/'training_complete.json')['worker_seconds'])
        else:
            log=(c/'notebook.log').read_text(encoding='utf8');check('M2 time cap expected',not status['complete'] and "TimeoutError: Saved before parent/worker cap" in log and state['updates']==135266)
            recent=[r for r in logs if r['epoch']==state['epoch']][-6:];rate=(recent[-1]['seconds']-recent[0]['seconds'])/(recent[-1]['updates']-recent[0]['updates'])
            record.update(stop_reason='Saved before parent/worker cap',recent_seconds_per_update=rate,remaining_training_only_hours=record['remaining_updates']*rate/3600,remaining_validation_epochs=11-state['epoch'])
        out[arm]=record
    baseline42=read(P.parent/'matched_visual_baseline/RESULT.json');full43=read(P.parent/'clip_patch_baseline/CSA_PER_CAPTION_H5_SEED43_FULL_XE10_RESULT.json')
    out['baseline43']['comparisons_VALID']={'baseline42':baseline42['metrics_by_epoch'][str(baseline42['best_epoch'])],'full43':full43['result']['metrics_by_epoch'][str(full43['result']['best_epoch'])]}
    out.update(status='SEED43_USER_RUNS_AUDITED',checks_passed=len(checks),checks=checks)
    (P/'SEED43_RUN1_RESULTS.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(checks=len(checks),baseline_best=out['baseline43']['best'],baseline_worker_hours=out['baseline43']['worker_seconds']/3600,m2_remaining=out['m2_43']['remaining_updates'],m2_training_only_hours=out['m2_43']['remaining_training_only_hours']),indent=2))
if __name__=='__main__':main()
