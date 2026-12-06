"""Host stdlib audit of saved text/receipts. No Torch, unpickling, Java or scorers."""
from collections import Counter,defaultdict
import base64
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zlib
from audit_common import (N,SEED,WEIGHT_SHA,VERSION,RULE,DATA_SHA,VOCAB_SHA,digest,read,sha,
                          jsonl,validate_beams,pair_options,manual_sample,wilson,descriptive,save)

HERE=Path(__file__).resolve().parent
CACHE=HERE/'run1_review_cache'
OUTPUT_VERSION='ducanh3/notebook7bc83c4c76/224' # User-confirmed output; weights remain v202.


def run():
    checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    def equal(a,b):
        if isinstance(a,dict):return set(a)==set(b) and all(equal(v,b[k]) for k,v in a.items())
        if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
        if isinstance(a,float):return math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-11)
        return a==b
    inv=read(CACHE/'ZIP_INVENTORY.json');stats=read(CACHE/'statistics.json');status=read(CACHE/'run_status.json')
    source=read(CACHE/'source_receipt.json');expected=read(HERE/'SOURCE_MANIFEST.json')['payload_sha256']
    check('18 submitted source hashes match',source==expected and len(source)==18)
    for name,digest_ in source.items():check('received source '+name,sha(CACHE/'source'/name)==digest_)
    check('automatic run complete, human labels absent',status['complete'] and status['phase']=='automatic_complete_manual_pending' and not status['human_labels_created'])
    check('frozen source version, no TRAIN/TEST optimization',status['source_version']==VERSION and status['checkpoint_sha256']==WEIGHT_SHA
          and not status['training'] and not status['DPO_or_SimPO_executed'] and not status['VALID_TEST_evaluated'])
    cohort=read(CACHE/'cohort.json');identities=cohort['ids'];records=cohort['records']
    check('cohort digest',digest({k:v for k,v in cohort.items() if k!='sha256'})==cohort['sha256'])
    check('5000 unique TRAIN rows/IDs',len(identities)==N and len(set(identities))==N
          and len(set(cohort['train_rows']))==N and all(0<=i<113287 for i in cohort['train_rows']))
    check('cohort rules/data/seed unchanged',cohort['rules']==RULE and cohort['seed']==SEED and cohort['data_sha256']==DATA_SHA)
    check('records and original splits',identities==[r['image_id'] for r in records]
          and set(r['source_split'] for r in records)=={'train','restval'}
          and Counter(r['source_split'] for r in records)==cohort['split_counts'])
    check('hash sampling order',identities==sorted(identities,key=lambda i:(hashlib.sha256(f'{SEED}:{i}'.encode()).hexdigest(),i)))
    check('reference identity',read(CACHE/'references_selected.json')=={str(r['image_id']):r['references'] for r in records})
    check('vocabulary digest',sha(CACHE/'vocabulary.json')==VOCAB_SHA)
    lock=read(CACHE/'generation_lock.json');cfg=read(CACHE/'runtime_config.json')
    check('generation locked before model',lock['created_before_model_load'] and lock['cohort_sha256']==cohort['sha256']
          and lock['source_hashes']==source and lock['beam']==5 and lock['maximum_new_tokens']==20 and not lock['training'] and not lock['rerank'])
    raw=[];workers=[]
    for rank in (0,1):
        receipt=read(CACHE/f'worker_rank{rank}.json');rows=list(jsonl(CACHE/f'candidates_rank{rank}.jsonl'));workers.append(receipt)
        check(f'GPU{rank} source seal',receipt['source_hashes']==source and receipt['checkpoint_sha256']==WEIGHT_SHA
              and receipt['cohort_sha256']==cohort['sha256'] and receipt['candidates_sha256']==sha(CACHE/f'candidates_rank{rank}.jsonl'))
        check(f'GPU{rank} exact independent shard',receipt['complete'] and receipt['images']==2500 and [r['image_id'] for r in rows]==identities[rank::2])
        check(f'GPU{rank} frozen',not receipt['training'] and receipt['weights_unchanged'])
        raw.extend(rows)
    validate_beams(raw,identities);check('5000 images x5 finite ordered beams',True)
    check('identical model tensor seals on GPUs',workers[0]['model_tensor_sha256']==workers[1]['model_tensor_sha256'])
    originals={(r['image_id'],b['beam_rank']):b for r in raw for b in r['candidates']}
    scored=list(jsonl(CACHE/'candidates_scored.jsonl'));byimage=defaultdict(list)
    check('25000 unique scored beams',len(scored)==25000 and len({(r['image_id'],r['beam_rank']) for r in scored})==25000)
    gt=read(CACHE/'ground_truth_selected.json');labels=read(CACHE/'label_source_receipt.json')
    check('label receipt SHA',labels['ground_truth_sha256']==sha(CACHE/'ground_truth_selected.json')
          and labels['selected_ptb_sha256']==sha(CACHE/'references_selected_ptb.json') and labels['cohort_sha256']==cohort['sha256'])
    check('TRAIN-only annotation+reference union receipt',labels['union_reconstructed_and_cache_matched'] and labels['TRAIN_only']
          and not labels['YOLO_labels'] and labels['documents']==113287)
    check('CHAIR source SHA',labels['chair_py_sha256']==sha(CACHE/'scorer_assets/chair.py'))
    counts=Counter();flagged_images=set();zero=[]
    for i,g in gt.items():
        if set(g['objects'])!=set(g['instance_objects'])|set(g['reference_objects']):raise AssertionError('GT union')
    check('5000 saved GT unions',len(gt)==N and set(map(int,gt))==set(identities))
    for r in scored:
        original=originals[(r['image_id'],r['beam_rank'])]
        if any(r[k]!=v for k,v in original.items()):raise AssertionError('Altered decoded candidate')
        supported=set(gt[str(r['image_id'])]['objects'])
        unsupported=[n for n in r['generated_objects'] if n not in supported]
        if unsupported!=[v['object'] for v in r['flagged_objects']]:raise AssertionError('Flag vs saved mapped nodes')
        if sorted(set(r['generated_objects'])&supported)!=r['supported_objects']:raise AssertionError('Supported nodes')
        if bool(unsupported)!=r['flagged']:raise AssertionError('Flag Boolean')
        if not math.isfinite(r['cider_raw']) or not math.isclose(r['cider_raw']*100,r['cider_x100'],abs_tol=1e-10):raise AssertionError('CIDEr scale')
        byimage[r['image_id']].append(r);counts.update(v['object'] for v in r['flagged_objects'])
        if r['flagged']:flagged_images.add(r['image_id'])
    check('all scored candidates match raw generation and mapped GT flags',True)
    allpairs=[];representatives=[];funnels=[]
    for record in records:
        i=record['image_id'];pairs,f=pair_options(byimage[i]);allpairs.extend(pairs)
        if pairs:representatives.append(pairs[0])
        count=gt[str(i)]['instances'];bucket='0-2' if count<=2 else '3-5' if count<=5 else '6+'
        funnels.append(dict(image_id=i,source_split=record['source_split'],instance_bucket=bucket,**f))
    check('all857 pairs replayed',equal(allpairs,list(jsonl(CACHE/'pairs_all.jsonl'))))
    check('285 representative choices replayed',equal(representatives,read(CACHE/'pairs_representative.json')))
    check('5000 per-image funnels replayed',funnels==read(CACHE/'funnel_per_image.json'))
    def group(items):
        ids={r['image_id'] for r in items};cand=[r for r in scored if r['image_id'] in ids]
        return dict(**{k:sum(bool(r[k]) for r in items) for k in ('distinct','mixed','cidermargin','length')},
            images=len(items),top1_CHAIRs=sum(r['flagged'] for r in cand if r['beam_rank']==0)/len(items) if items else None,
            pool5_flag_rate=sum(r['flagged'] for r in cand)/len(cand) if cand else None)
    check('full funnel and both strata statistics',equal(stats['funnel'],group(funnels))
          and equal(stats['by_source_split'],{s:group([r for r in funnels if r['source_split']==s]) for s in ('train','restval')})
          and equal(stats['by_instance_bucket'],{s:group([r for r in funnels if r['instance_bucket']==s]) for s in ('0-2','3-5','6+')}))
    ci=wilson(len(representatives),N)
    check('unique image CI/extrapolation',equal(ci,stats['pair_image_rate_CI95'])
          and equal([113287*v for v in ci],stats['projected_full_TRAIN_images']['CI95']))
    check('top1 and pooled flags + object occurrence counts',sum(r['flagged'] for r in scored if r['beam_rank']==0)==144
          and sum(r['flagged'] for r in scored)==812 and len(flagged_images)==406 and dict(counts)==stats['flagged_object_occurrences'])
    check('CIDEr top1 aggregate from saved scores',math.isclose(sum(r['cider_x100'] for r in scored if r['beam_rank']==0)/N,stats['top1_CIDEr_x100']))
    length_sign=Counter('shorter' if p['chosen_length']<p['rejected_length'] else 'longer' if p['chosen_length']>p['rejected_length'] else 'equal' for p in representatives)
    for field,values in [('delta_CIDEr_x100',[p['delta_cider_x100'] for p in representatives]),
                         ('signed_length_chosen_minus_rejected',[p['chosen_length']-p['rejected_length'] for p in representatives]),
                         ('relative_length_gap',[p['relative_length_gap'] for p in representatives]),
                         ('chosen_supported_object_classes',[len(p['chosen_supported_objects']) for p in representatives])]:
        check('descriptive statistics '+field,equal(descriptive(values),stats[field]))
    check('frozen predeclared size gate fails',not stats['numeric_size_gate'] and len(representatives)<RULE['minimum_pair_images']
          and stats['manual_gate'] is None and stats['shortcut_review']=='PENDING')
    metric=read(CACHE/'cider_adapter_receipt.json');fixture=read(CACHE/'scorer_runtime_check.json')
    check('fixed full TRAIN IDF receipt and tested adapter',metric['training_documents']==113287 and metric['exactly_one_replacement']
          and fixture['passed'] and fixture['standard_full_equals_adapted'] and fixture['subset_keeps_full_IDF_scores']
          and metric['upstream_source_sha256']==fixture['upstream_source_sha256'] and metric['adapted_source_sha256']==fixture['adapted_source_sha256'])
    manifest=read(CACHE/'manual_manifest.json');key=read(CACHE/'manual_key_DO_NOT_SHOW.json')
    selected=manual_sample(representatives)
    check('uniform200 manual image selection',len(key)==200 and {p['image_id'] for p in selected}=={p['image_id'] for p in key.values()})
    inventory={r['name']:r for r in inv['files']};photos=read(CACHE/'manual_image_receipt.json');pages={}
    for role,name in [('primary','review_primary.html'),('second','review_second_rater.html')]:
        html=(CACHE/name).read_text(encoding='utf-8');part=html.split('const rows=',1)[1].split(', reviewSha=',1)[0];rows=json.loads(part);pages[role]=rows
        expected_ids=manifest['pair_ids'] if role=='primary' else manifest['second_rater_pair_ids']
        check(role+' page selection',[r['pair_id'] for r in rows]==expected_ids)
        check(role+' blind fields',all(set(r)=={'pair_id','image_id','A','B','image_data'} for r in rows))
        for r in rows:
            p=key[r['pair_id']];side=p['chosen_side']
            if r[side]!=p['chosen'] or r['B' if side=='A' else 'A']!=p['rejected']:raise AssertionError('A/B key mismatch')
            rawimage=base64.b64decode(r['image_data'].split(',',1)[1],validate=True);receipt=photos[str(r['image_id'])]
            if hashlib.sha256(rawimage).hexdigest()!=receipt['sha256'] or not rawimage.startswith(b'\xff\xd8'):raise AssertionError('Embedded JPEG')
            item=inventory[receipt['path']]
            if zlib.crc32(rawimage)!=item['crc'] or len(rawimage)!=item['size']:raise AssertionError('Embedded image vs ZIP member')
        check(role+' all embedded images/hash/CRC and A/B mappings',True)
        script=html.split('<script>',1)[1].split('</script>',1)[0]
        with tempfile.TemporaryDirectory() as temp:
            js=Path(temp)/'page.js';js.write_text(script,encoding='utf-8')
            result=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
            check(role+' JavaScript syntax',result.returncode==0)
    check('manual review identity',digest([{k:v for k,v in r.items() if k!='image_data'} for r in pages['primary']])==manifest['review_sha256'])
    check('all200 review images ready and no labels created',manifest['all_images_ready'] and not manifest['human_labels_created']
          and len(photos)==200 and all(r['ok'] for r in photos.values()))
    lookup={(r['image_id'],r['beam_rank']):r for r in scored}
    rejected_counts=Counter(v['object'] for p in representatives for v in p['rejected_flagged_objects'])
    orange=[r for r in scored if any(v['object']=='orange' for v in r['flagged_objects'])]
    result=dict(status='V224_AUTOMATIC_AUDIT_VERIFIED_SIZE_GATE_FAIL_MANUAL_PENDING',output_version=OUTPUT_VERSION,
        source_checkpoint_version=VERSION,source_checkpoint_sha256=WEIGHT_SHA,zip_sha256=inv['sha256'],
        metadata_checks=len(checks),passed=checks,metrics=stats,
        derived=dict(all_flagged_images=406,all_five_flagged_images=406-374,no_flag_images=N-406,
            flagged_candidates=812,flagged_object_mentions=sum(counts.values()),dining_table_mentions=counts['dining table'],
            dining_table_mention_fraction=counts['dining table']/sum(counts.values()),
            representative_rejected_class_counts=dict(rejected_counts),length_sign_counts=dict(length_sign),
            chosen_length_mean=sum(p['chosen_length'] for p in representatives)/len(representatives),
            rejected_length_mean=sum(p['rejected_length'] for p in representatives)/len(representatives),
            rejected_supported_classes_mean=sum(len(lookup[p['image_id'],p['rejected_rank']]['supported_objects']) for p in representatives)/len(representatives),
            orange_flagged_candidates=len(orange),orange_flagged_unique_images=len({r['image_id'] for r in orange}),
            orange_adjective_examples=[dict(image_id=r['image_id'],caption=r['caption']) for r in orange[:4]],
            generation_wall_max_rank_seconds=max(r['seconds'] for r in workers),
            generation_time_excludes='setup, API, CPU metadata/scorers, review image preparation; not billing or full run time'),
        interpretation='Beam-only source misses predeclared500-image gate. Even374 mixed images before filters cannot reach it. Manual200 first; no threshold change or automatic DPO/SimPO.',
        limitations=['No local inference/Torch/pickle/Java/metric scorers run.',
                     'Full113287 ID membership/lowest-hash selection and DF corpus are runtime-receipt/source-verified; full arrays/DF absent from review ZIP.',
                     'Instance originals/pickle/checkpoint binaries are not in review ZIP; original hashes are receipt-only.',
                     'Saved mapped object flags and score aggregates replayed, not a fresh CHAIR/CIDEr computation.',
                     'Human accuracy/true hallucination not measured. CHAIR lexical flags may misread orange as fruit in color phrases.',
                     'Assistant inspected aggregate and automatic keys for integrity, so is not an independent blind human annotator.'],
        local_models_executed=False,local_scorers_executed=False,manual_labels_created=False)
    (HERE/'RUN1_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    save(HERE/'RUN1_ZIP_MANIFEST.json',dict(zip=inv['path'],sha256=inv['sha256'],bytes=inv['bytes'],files=len(inv['files']),
         cached_texts=sum(r['cached'] for r in inv['files']),raw_review_cache_ignored=True))
    delivery={}
    for name,filename in [('review_primary.html','PREFERENCE_TRAIN5000_V224_REVIEW.html'),('review_second_rater.html','PREFERENCE_TRAIN5000_V224_SECOND_RATER.html')]:
        dest=Path('C:/Users/leduc/Downloads')/filename;shutil.copy2(CACHE/name,dest)
        check('Downloads copy '+name,sha(dest)==sha(CACHE/name));delivery[name]=dict(path=str(dest),sha256=sha(dest))
    save(HERE/'RUN1_REVIEW_DELIVERY.json',dict(output_version=OUTPUT_VERSION,files=delivery,labels_empty=True,
         manual_pair_ids_sha256=digest(manifest['pair_ids']),browser_render_checked=False))
    result['metadata_checks']=len(checks)
    save(HERE/'RUN1_RESULT.json',result)
    print(result['status'],len(checks),'checks;25000 candidates,857pairs/285images;200 embedded review images.')


if __name__=='__main__':run()
