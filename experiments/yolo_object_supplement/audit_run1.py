"""Audit cached user-run text/NumPy artifacts; no model/Torch/official scorer."""
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.extend([str(HERE.parent/'clip_patch_baseline'),str(HERE.parent/'csa_paper'),
                 str(HERE.parent/'prompt_region_coverage'),str(HERE.parent/'prompt_region_train_audit'),str(ROOT)])
from experiment_data import supplement,check_preserved,CHECKPOINT_SHA,VERSION,POLICY
from semantic_data import record_arrays,ARRAYS
from coverage_data import yolo_regions,canonical_sha
from captioning.upt_prompts import noun
from saved_quality_data import chair_counts,check_rows


def run():
    cache=json.loads((ROOT/'tmp/review_cache/yolo_object_supplement_valid1000_run1/archive_text.json').read_text(encoding='utf-8'))
    texts=cache['texts'];inventory={r['name']:r for r in cache['inventory']};checks=[]
    def check(value,description):
        if not value:raise AssertionError(description)
        checks.append(description)
    def read(name):return json.loads(texts[name])
    expected=json.loads((HERE/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['source_sha256']
    check(len(inventory)==len(cache['inventory'])==74,'74 unique archive members')
    for name,value in texts.items():
        check(hashlib.sha256(value.encode()).hexdigest()==inventory[name]['sha256'],'cached text SHA: '+name)
    check(read('source_receipt.json')==expected,'34 packaged source locks')
    for name,digest in expected.items():
        check(inventory['source/'+name]['sha256']==digest,'archived source: '+name)
    for name in ('experiment_data.py','run_compare.py','score_compare.py','PROTOCOL.md','VALID_LOCK.json'):
        check(hashlib.sha256((HERE/name).read_text(encoding='utf-8').encode()).hexdigest()==expected[name],'trusted local source: '+name)
    lock=json.loads((HERE/'VALID_LOCK.json').read_text(encoding='utf-8'))
    cohort=read('cohort.json');ids=cohort['valid_ids']
    check(canonical_sha({k:v for k,v in cohort.items() if k!='sha256'})==cohort['sha256'],'cohort canonical seal')
    check(ids==lock['valid_ids'] and cohort['valid_rows']==lock['valid_rows'] and len(set(ids))==1000,'same locked VALID1000 rows/IDs')
    check(set(ids)<=set(read('validation_cache_lock.json')['expected_test_ids']),'cohort belongs to sealed VALID cache')
    checkpoint=read('checkpoint_source.json')
    check(checkpoint['version']==VERSION and checkpoint['sha256']==CHECKPOINT_SHA,'exact202 checkpoint provenance receipt')
    status=read('run_status.json')
    check(status['complete'] and status['phase']=='complete' and not status['training'] and not status['test_used'] and not status['reranking'],'completed frozen VALID-only run')
    source=read('native_selected1000.json');additions=read('additions.json');detector=read('YOLO_selected1000.json')
    check([r['coco_id'] for r in source]==ids==[r['coco_id'] for r in additions],'native/additions ID order')
    check(all(r['group']=='val' for r in source),'all native rows VALID')
    check(set(detector)=={r['filename'] for r in source},'exact selected YOLO filename set')
    # All dictionary-missing counters are zero in this run. Membership in the original410 dictionary
    # remains a runtime/vector-SHA contract; we can replay policy with all requested noun strings.
    lexicon=set()
    for row in source:
        lexicon.update(o['text'] for o in row['objects']);lexicon.update(r['text'] for r in row['relations'])
    for raw in detector.values():
        for obj in raw if isinstance(raw,list) else raw['objects']:
            lexicon.add(noun(' '.join(obj['label'].lower().replace('_',' ').split())))
    lexicon=sorted(lexicon);arrays={k:[] for k in ARRAYS};changed=[];total=0
    for row,receipt in zip(source,additions):
        raw=detector[row['filename']];regions=yolo_regions(raw,receipt['width'],receipt['height'])
        objects=raw if isinstance(raw,list) else raw['objects']
        for r in regions:r['label']=' '.join(objects[r['source_index']]['label'].lower().replace('_',' ').split())
        candidate,replay=supplement(row,regions,lexicon)
        check(replay=={k:v for k,v in receipt.items() if k not in ('coco_id','filename','width','height')},'prediction-only selection replay: '+str(row['coco_id']))
        before=record_arrays(row,lexicon);after=record_arrays(candidate,lexicon)
        check_preserved(before,after,len(row['objects']))
        check(True,'existing object/relation tensor invariance: '+str(row['coco_id']))
        for k in arrays:arrays[k].append(after[k])
        total+=len(receipt['added'])
        if receipt['added']:changed.append(row['coco_id'])
    guard=read('input_guard.json')
    check(changed==cohort['changed_ids'] and len(changed)==232 and total==301,'232 changed input images/301 additions')
    check(guard['passed'] and guard['changed_images']==232 and guard['added_slots']==301 and guard['policy']==POLICY,'input guard counts/policy')
    for name,values in arrays.items():
        if name in ('object_text_id','relation_text_id'):continue
        stream=io.BytesIO();np.save(stream,np.stack(values),allow_pickle=False)
        check(hashlib.sha256(stream.getvalue()).hexdigest()==guard['candidate_arrays_sha256']['sem_'+name+'.npy'],'reconstructed candidate array SHA: '+name)
    check(guard['text_vectors_sha256']==json.loads((HERE/'TEXT_VECTOR_LOCK.json').read_text())['prompt_embeddings.npy'],'original175 text-vector SHA reported')
    captions={};metrics={};counts={};cider={};flags={};chair={};workers={};pre={}
    for arm in ('native','supplement'):
        rows=read(arm+'/captions.json');check_rows(rows,ids);captions[arm]={r['coco_id']:r for r in rows}
        workers[arm]=read(arm+'/worker.json');pre[arm]=read(arm+'/preflight.json');receipt=workers[arm]
        check(receipt['complete'] and receipt['weights_unchanged'] and receipt['no_training'] and receipt['images']==1000,'complete/frozen arm: '+arm)
        check(receipt['source_checkpoint_sha256']==CHECKPOINT_SHA and receipt['source_hashes']==expected and receipt['cohort_sha256']==cohort['sha256'],'same lineage/cohort/source: '+arm)
        check(inventory[arm+'/captions.json']['sha256']==receipt['captions_sha256'],'caption SHA: '+arm)
        check(pre[arm]['passed'] and pre[arm]['parameters']==53183736 and pre[arm]['frozen'],'GPU preflight receipt: '+arm)
        chair[arm]={r['image_id']:r for r in read(arm+'/chair_output.json')['sentences']}
        point,count=chair_counts(read(arm+'/chair_output.json'),rows);counts[arm]=count
        scored=read(arm+'/metrics.json');metrics[arm]=scored['metrics']
        check(count==scored['counts'] and all(abs(point[k]-metrics[arm][k])<1e-12 for k in point),'CHAIR integer totals/ratios: '+arm)
        values=read(arm+'/cider_per_image.json');cider[arm]={r['coco_id']:r['CIDEr'] for r in values}
        check(len(values)==1000 and set(cider[arm])==set(ids),'CIDEr IDs: '+arm)
        check(abs(np.mean(list(cider[arm].values()))-metrics[arm]['CIDEr'])<1e-12,'CIDEr mean: '+arm)
        check(abs(np.mean([len(r['caption'].split()) for r in rows])-metrics[arm]['mean_words'])<1e-12,'caption length mean: '+arm)
        flags[arm]={i:bool(chair[arm][i]['mscoco_hallucinated_words']) for i in ids}
        for r in rows:
            check(r['caption']==chair[arm][r['coco_id']]['caption'],'CHAIR caption identity: '+arm+'/'+str(r['coco_id']))
    check(workers['native']['model_tensor_sha256']==workers['supplement']['model_tensor_sha256']==pre['native']['model_tensor_sha256']==pre['supplement']['model_tensor_sha256'],'identical model tensor hash receipts')
    check(pre['native']['patch_batch_sha256']==pre['supplement']['patch_batch_sha256'],'identical first patch batch receipts')
    check(read('native/reference_ptb.json')==read('supplement/reference_ptb.json'),'identical reference subset/IDF inputs')
    baseline=hashlib.sha256(json.dumps(sorted((i,r['caption']) for i,r in captions['native'].items()),separators=(',',':')).encode()).hexdigest()
    check(baseline==lock['native_caption_pairs_sha256'],'all native captions reproduce archived202')
    compare=read('comparison.json');delta={k:metrics['supplement'][k]-metrics['native'][k] for k in metrics['native']}
    check(delta==compare['candidate_minus_native'],'all metric deltas')
    sorted_ids=sorted(ids);values=np.array([[cider['supplement'][i]-cider['native'][i],int(flags['supplement'][i])-int(flags['native'][i])] for i in sorted_ids])
    rng=np.random.default_rng(20261130);samples=np.concatenate([values[rng.integers(0,1000,(250,1000))].mean(1) for _ in range(40)])
    interval=np.quantile(samples,[.025,.975],axis=0).T
    check(np.array_equal(interval,np.array([compare['paired_CI95']['CIDEr'],compare['paired_CI95']['CHAIRs']])),'paired10000 bootstrap replay')
    changed_set=set(changed);changed_caption=[i for i in ids if captions['native'][i]['caption']!=captions['supplement'][i]['caption']]
    check(len(changed_caption)==compare['changed_captions']==26 and set(changed_caption)<=changed_set,'26 top1 changes, all in232 modified-input images')
    same_caption_added=[i for i in changed if i not in changed_caption]
    changed_scores=sum(abs(captions['native'][i]['score']-captions['supplement'][i]['score'])>1e-6 for i in same_caption_added)
    check(len(same_caption_added)==changed_scores==206,'206 same-caption added images have changed decoder scores')
    check(all(cider['native'][i]==cider['supplement'][i] for i in ids if i not in changed_caption),'unchanged captions have identical CIDEr')
    def through_eos(tokens):return tokens[:tokens.index(2)+1] if 2 in tokens else tokens
    check(all(captions['native'][i]['caption']==captions['supplement'][i]['caption']
              and captions['native'][i]['score']==captions['supplement'][i]['score']
              and through_eos(captions['native'][i]['ids'])==through_eos(captions['supplement'][i]['ids'])
              for i in ids if i not in changed_set),'all768 untouched inputs have identical captions/active tokens/scores')
    padding_only_differences=sum(captions['native'][i]['ids']!=captions['supplement'][i]['ids'] for i in ids if i not in changed_set)
    cleared=[i for i in ids if flags['native'][i] and not flags['supplement'][i]];new=[i for i in ids if not flags['native'][i] and flags['supplement'][i]]
    check(cleared==[518188] and not new and compare['cleared_CHAIR_flags']==1 and compare['new_CHAIR_flags']==0,'CHAIR transitions1 cleared/0new')
    check(not compare['numerical_continue_gate'] and not compare['gates']['CIDEr_gain_at_least_half_point'],'pre-registered continue gate FAIL')
    target_mentions=[]
    for receipt in additions:
        i=receipt['coco_id']
        for obj in receipt['added']:
            target_mentions.append(dict(coco_id=i,label=obj['label'],before=obj['label'] in chair['native'][i]['mscoco_generated_words'],after=obj['label'] in chair['supplement'][i]['mscoco_generated_words']))
    pairs=[dict(coco_id=i,added_classes=[o['label'] for o in additions[ids.index(i)]['added']],native=captions['native'][i]['caption'],supplement=captions['supplement'][i]['caption'],
         CIDEr_delta_points=100*(cider['supplement'][i]-cider['native'][i]),native_hallucinated_words=chair['native'][i]['mscoco_hallucinated_words'],
         supplement_hallucinated_words=chair['supplement'][i]['mscoco_hallucinated_words']) for i in changed_caption]
    result=dict(status='FROZEN_SUPPLEMENT_PILOT_COMPLETE_GATE_FAIL',date='2026-11-30',output_version=208,output_notebook=None,
        output_notebook_note='User supplied208 only; notebook owner/slug not separately confirmed. Input-source log belongs checkpoint202, not proof of output owner.',
        checkpoint_version=VERSION,checkpoint_sha256=CHECKPOINT_SHA,zip_sha256=cache['zip_sha256'],archive_files=74,source_files=34,
        comparison=compare,CHAIR_counts=counts,checks_passed=len(checks),checks=checks,
        added_but_top1_unchanged=dict(images=206,decoder_score_changed_above_1e_minus6=changed_scores),
        untouched_inputs_padding_length_only_differences=padding_only_differences,
        changed_caption_CIDEr_direction=dict(positive=sum(p['CIDEr_delta_points']>0 for p in pairs),negative=sum(p['CIDEr_delta_points']<0 for p in pairs)),
        target_class_mentions_CHAIR_parser=dict(added_slots=301,before=sum(r['before'] for r in target_mentions),after=sum(r['after'] for r in target_mentions),
             gained=sum(not r['before'] and r['after'] for r in target_mentions),lost=sum(r['before'] and not r['after'] for r in target_mentions)),
        worker_seconds={a:workers[a]['seconds'] for a in workers},
        limitations=['No local Torch/model/official metric scorer; saved text/counts/NumPy calculations only.',
            'Model checkpoint/tensor, source dataset, cached array and embedding SHA identities are runtime receipts; binary assets absent from review ZIP.',
            'Replayed prediction selection assuming all requested noun strings eligible, consistent with zero missing-embedding counters. Original410 dictionary/text-ID arrays not independently available; seven non-text candidate array SHAs independently reconstructed.',
            'One frozen model/reusedVALID1000/subsetIDF/inference-only distribution change. No visual image review in this ZIP. CHAIR category mentions do not prove object/action/attribute truth.',
            'Small point changes/intervals touching0 do not prove improvement, equivalence, or harm. Only one caption flag cleared.'],
        recommendation='Retain original v202. Do not scale this inference-only addition policy or run TEST automatically. Retraining with YOLO inputs and alternative relevance learning remain untested, require a separate decision.')
    for name,value in [('RUN1_RESULT.json',result),('RUN1_CHANGED_CAPTIONS.json',pairs),('RUN1_ZIP_MANIFEST.json',dict(zip_sha256=cache['zip_sha256'],files=cache['inventory']))]:
        (HERE/name).write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(checks_passed=len(checks),metric_delta=delta,changed_captions=26,cleared=cleared,score_changes_same_caption=changed_scores),ensure_ascii=True))


if __name__=='__main__':run()
