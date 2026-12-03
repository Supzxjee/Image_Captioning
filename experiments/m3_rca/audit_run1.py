"""Audit cached user-run evidence only. No ZIP reread, Torch, inference or metric execution."""
import hashlib
import json
import math
from pathlib import Path
import statistics

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=HERE/'run1_review_cache'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    checks=[]
    def check(name,ok):
        checks.append(dict(check=name,passed=bool(ok)))
        if not ok:raise ValueError(name)
    inv=read(HERE/'RUN1_ZIP_INVENTORY.json');progress=read(CACHE/'progress.json');receipt=read(CACHE/'checkpoint_receipt.json')
    best=read(CACHE/'best_receipt.json');identity=read(CACHE/'identity.json');source=read(CACHE/'source_receipt.json')
    check('47 source seals match prepared delivery',source['sha256']==read(HERE/'BUILD_MANIFEST.json')['source_sha256'] and len(source['sha256'])==47)
    for name,h in source['sha256'].items():check('Source '+name,sha(CACHE/'source'/name)==h)
    for e in inv['entries']:
        if e.get('cached'):check('Cached ZIP text '+e['name'],sha(CACHE/e['name'])==e['sha256'])
    check('Expected partial scope',read(CACHE/'run_status.json')==dict(complete=False,method='full_b16_m3_rca_roi_ce10_v1',seed=42,epochs_requested=10,test_used=False,SCST=False,reranking=False))
    check('Only KeyboardInterrupt evidenced','KeyboardInterrupt' in (CACHE/'failure.txt').read_text() and not (CACHE/'training_complete.json').exists())
    check('Exact progress exposure',progress['epoch']==9 and progress['phase']=='train' and progress['batch_cursor']==13812 and progress['updates']==155500 and progress['updates']==8*17711+progress['batch_cursor'] and progress['caption_events']==8*566747+13812*32)
    check('Checkpoint cursor receipt agrees',all(receipt[k]==progress[k] for k in ('epoch','phase','updates')))
    check('Checkpoint training log seal',sha(CACHE/'training.jsonl')==receipt['training_log_sha256'])
    check('Fresh B16 CE10 joint recipe',identity['seed']==42 and identity['epochs']==10 and identity['global_batch']==32 and identity['rca_lambda']==.05 and identity['rca_temperature']==.1 and identity['feature_profile']['model_id']=='openai/clip-vit-base-patch16' and not identity['sharing'] and not identity['test_used'])
    for rank in (0,1):
        guard=read(CACHE/f'rca_guard_rank{rank}.json');pre=read(CACHE/f'preflight_rank{rank}.json');acc=read(CACHE/f'accelerate_runtime_rank{rank}.json')
        check(f'Actual CUDA/shared projection/padding/inference guard rank{rank}',guard['passed'] and guard['parameters']==53183736 and guard['shared_projection_gradient'] and guard['empty_nan_padding'] and guard['inference_exact'] and guard['initial_tensor_sha256']==identity['initial_sha256'])
        check(f'Preflight rank{rank}',pre['passed'] and pre['causal'] and pre['ordinary_DDP_gradient_parity'] and pre['beam_score_rescore'] and pre['initial_tensor_sha256']==identity['initial_sha256'])
        check(f'FP32 Accelerate DDP rank{rank}',acc['precision']=='no' and acc['version']=='1.15.0' and acc['processes']==2 and acc['accumulation']==1)
    for file in ('rca_joint_parity.json','full_parity.json'):
        cases=read(CACHE/file);check(file+' first32+tail27',len(cases)==2 and {r['case'] for r in cases}=={'first32','tail27'} and all(r['passed'] for r in cases))
    pairs=read(CACHE/'rca_pairs_manifest.json')
    check('TRAIN cache manifest identity',sha(CACHE/'rca_pairs_manifest.json')==identity['rca_pair_cache']['manifest_sha256'] and pairs['pairs']==identity['rca_pair_cache']['pairs']==231668 and not pairs['heldout_labels_used'] and not pairs['test_features_used'])
    check('Cache producer source seals',pairs['producer_sha256']=={n:source['sha256'][n] for n in ('rca_pairs.py','rca_annotations.py')})
    check('Coverage class counts',sum(pairs['positive_classes'].values())==pairs['counts']['eligible_slots'] and pairs['eligible_images']<=pairs['train_images']==113287)
    ids=None;history=progress['history'];captions_total=0
    for point in history:
        epoch=point['epoch'];folder=CACHE/'evaluations'/f'epoch_{epoch:02d}'
        for name,h in point['files_sha256'].items():check(f'Epoch{epoch} sealed '+name,sha(folder/name)==h)
        rows=read(folder/'val_rank0.json')+read(folder/'val_rank1.json');current={r['coco_id'] for r in rows}
        check(f'Epoch{epoch} complete5000 cohort',len(rows)==len(current)==5000 and (ids is None or current==ids));ids=current;captions_total+=len(rows)
        per=read(folder/'cider_per_image.json');check(f'Epoch{epoch} CIDEr aggregate',len(per)==5000 and {r['coco_id'] for r in per}==ids and math.isclose(statistics.fmean(r['CIDEr'] for r in per),point['CIDEr'],abs_tol=1e-12))
        workers=[read(folder/f'worker{r}.json') for r in (0,1)]
        check(f'Epoch{epoch} NLL aggregate',all(w['complete'] and w['images']==2500 for w in workers) and math.isclose(sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers),point['NLL'],abs_tol=1e-12))
        check(f'Epoch{epoch} caption word diagnostics',math.isclose(statistics.fmean(len(r['caption'].split()) for r in rows),point['mean_words'],abs_tol=1e-12) and sum(len(r['caption'].split())<=2 for r in rows)==point['short_le2'])
    check('Eight complete validation epochs',[p['epoch'] for p in history]==list(range(1,9)))
    chosen=max(history,key=lambda p:p['CIDEr']);check('Best selection receipt',chosen['epoch']==best['epoch']==progress['best_epoch']==8 and chosen['CIDEr']==best['CIDEr']==progress['best_CIDEr'])
    logs=[json.loads(line) for line in (CACHE/'training.jsonl').read_text().splitlines()]
    check('Finite log objective/gradients',all(math.isfinite(r[k]) for r in logs for k in ('NLL','RCA','RCA_pair_weight','RCA_weighted_accuracy','grad_norm')))
    check('Log ordered and checkpoint prefix intact',all(a['updates']<b['updates'] for a,b in zip(logs,logs[1:])) and logs[-1]['updates']<=progress['updates'])
    old=read(ROOT/'experiments/clip_patch_baseline/CSA_PER_CAPTION_FULL_XE10_RESULT.json')
    comparison=[dict(epoch=p['epoch'],Full_B16_CIDEr=old['history'][p['epoch']-1]['CIDEr']*100,RCA_CIDEr=p['CIDEr']*100,delta_CIDEr=(p['CIDEr']-old['history'][p['epoch']-1]['CIDEr'])*100,Full_B16_NLL=old['history'][p['epoch']-1]['NLL'],RCA_NLL=p['NLL']) for p in history]
    last=logs[-30:];speed=statistics.median((b['seconds']-a['seconds'])/(b['updates']-a['updates']) for a,b in zip(last,last[1:]))
    r=dict(status='PARTIAL_INTERRUPTED',date='2026-12-03',source_version=None,archive_sha256=inv['archive_sha256'],checks=checks,source_files=47,cached_text_files=len([e for e in inv['entries'] if e.get('cached')]),validation_captions_verified=captions_total,
        progress=progress,checkpoint_receipt=receipt,best_receipt=best,remaining_updates=177110-progress['updates'],remaining_caption_events=5667470-progress['caption_events'],completed_fraction=progress['updates']/177110,
        comparison= comparison,delta_vs_old_full_best_CIDEr=(best['CIDEr']-old['metrics_by_epoch'][str(old['best_epoch'])]['CIDEr'])*100,
        cache_coverage=dict(train_images=pairs['train_images'],eligible_images=pairs['eligible_images'],eligible_image_fraction=pairs['eligible_images']/pairs['train_images'],native_slots=pairs['counts']['native_slots'],eligible_slots=pairs['counts']['eligible_slots'],eligible_slot_fraction=pairs['counts']['eligible_slots']/pairs['counts']['native_slots'],pairs=pairs['pairs'],positive_classes=len(pairs['positive_classes'])),
        logged_RCA_by_epoch=[dict(epoch=e,logged_points=len(rr),median_loss=statistics.median(z['RCA'] for z in rr),median_weighted_accuracy=statistics.median(z['RCA_weighted_accuracy'] for z in rr)) for e in range(1,10) if (rr:=[z for z in logs if z['epoch']==e])],
        timing=dict(last_logged_worker_seconds=logs[-1]['seconds'],recent_seconds_per_update=speed,remaining_train_only_seconds=speed*(177110-progress['updates']),scope='Recent log intervals, not setup/validation/final-scoring/session/billing guarantee'),
        limits=['No CHAIR or completed CE10/final quality result yet.','Single seed, reusedVALID and extra TRAIN instance supervision; not isolated causal proof of RCA.','Raw cached CLS revision compatibility assumed, not independently verified.','KeyboardInterrupt does not distinguish manual stop from platform interruption.','Checkpoint binaries absent from ZIP; receipt hashes only, no local model/scorer replay.'],models_executed_locally=False)
    (HERE/'RUN1_RESULT.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in r.items() if k in ('status','source_files','cached_text_files','validation_captions_verified','remaining_updates','remaining_caption_events','completed_fraction','comparison','delta_vs_old_full_best_CIDEr','cache_coverage','timing','logged_RCA_by_epoch')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
