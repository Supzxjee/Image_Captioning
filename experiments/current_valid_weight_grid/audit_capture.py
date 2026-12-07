"""Audit cached VALID metadata/selection only; never run captioner or metrics."""
import gzip,hashlib,json,math,shutil,re
from collections import Counter
from pathlib import Path
from weight_calibration_data import choose,ORIGINAL,split_ids
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];CACHE=HERE/'capture_review_cache'
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    checks=[]
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    inventory=read(CACHE/'ZIP_INVENTORY.json')
    for r in inventory['files']:check('cacheSHA '+r['name'],sha(CACHE/r['name'])==r['sha256'])
    receipt=read(CACHE/'VALID_BUNDLE_RECEIPT.json');bundle=CACHE/'VALID_CANDIDATES.json.gz';packed=bundle.read_bytes();raw=gzip.decompress(packed)
    check('compressed bundle SHA',sha(bundle)==receipt['sha256'])
    check('raw bundle SHA',hashlib.sha256(raw).hexdigest()==receipt['raw_sha256'])
    data=json.loads(raw)
    check('scope',data['schema']=='current_VALID5000_candidates_v1' and data['training'] is False and data['test_used'] is False)
    status=read(CACHE/'run_status.json');check('complete no scorer/train/testdecode',status==dict(complete=True,training=False,test_decoding=False,official_scoring=False))
    check('capture source SHA',read(CACHE/'capture_sources_sha.json')['raw_sha256']==read(HERE/'CAPTURE_ASSETS.json')['raw_sha256'])
    testids=set(read(ROOT/'experiments/clip_patch_baseline/TEST199_LOCK.json')['expected_test_ids'])
    expected={'CE43':('ducanh3/notebook7bc83c4c76/179','a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'),'SCST2_43':('ducanh3/notebook7bc83c4c76/202','5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb')}
    summaries={}
    for stage,(version,digest) in expected.items():
        a=data['arms'][stage];out=CACHE/stage;rerank=out/'rerank';ids=[r['coco_id'] for r in a['records']]
        check('cohort '+stage,len(ids)==len(set(ids))==5000 and ids==sorted(ids) and not set(ids)&testids)
        check('checkpoint '+stage,a['checkpoint']['version']==version and a['checkpoint']['sha256']==digest and read(out/'checkpoint_source.json')==a['checkpoint'])
        locked=read(out/'test_lock.json');check('locked VALID '+stage,locked['expected_test_ids']==ids and locked['checkpoint_sha256']==digest and locked['beam_width']==5 and locked['max_new_tokens']==20 and not locked['length_normalization'])
        check('reference cohort '+stage,len(a['references'])==5000 and {r['coco_id'] for r in a['references']}==set(ids))
        check('reference bytes '+stage,read(out/'test_references.json')==a['references'])
        beams={};scores={}
        for rank in (0,1):
            b=out/f'beams_rank{rank}.json';w=read(out/f'worker{rank}.json')
            check('beams receipt '+stage+str(rank),w['complete'] and w['images']==2500 and w['checkpoint_sha256']==digest and w['beams_sha256']==sha(b) and w['caption_sha256']==sha(out/f'captions_rank{rank}.json'))
            records=read(b);check('beam shard '+stage+str(rank),[r['coco_id'] for r in records]==ids[rank::2]);beams.update({r['coco_id']:r for r in records})
            f=rerank/f'scores_rank{rank}.jsonl';w=read(rerank/f'worker{rank}.json')
            check('CLIP receipt '+stage+str(rank),w['complete'] and w['images']==2500 and w['scored_pairs']==12500 and w['scores_sha256']==sha(f))
            records=[json.loads(s) for s in f.read_text().splitlines()];check('CLIP shard '+stage+str(rank),[r['coco_id'] for r in records]==ids[rank::2]);scores.update({r['coco_id']:r for r in records})
        for row in a['records']:
            i=row['coco_id'];c=row['candidates']
            check('five matched candidates '+stage+'/'+str(i),len(c)==5 and all(x['caption']==b['caption'] and x['logprob']==b['logprob'] and x['clipscore']==v for x,b,v in zip(c,beams[i]['candidates'],scores[i]['clipscore'])))
            check('finite features '+stage+'/'+str(i),all(all(math.isfinite(x[k]) for k in ('decoder_score','clip_score_normalized','object_score')) for x in c))
            from_scores=[]
            for field in ('logprob','clipscore'):
                values=[x[field] for x in c];lo,hi=min(values),max(values)
                from_scores.append([1.]*5 if lo==hi else [(v-lo)/(hi-lo) for v in values])
            check('normalized features '+stage+'/'+str(i),all(abs(x['decoder_score']-d)<1e-12 and abs(x['clip_score_normalized']-v)<1e-12 and abs(x['object_score']-(x['object_consistency']['score']+1)/2)<1e-12 for x,d,v in zip(c,*from_scores)))
            check('original rank replay '+stage+'/'+str(i),choose(row,ORIGINAL)==row['selected_rank']==scores[i]['selected_rank'])
        if stage=='SCST2_43':
            historical={r['coco_id']:r['caption'] for r in read(ROOT/'experiments/beam_scst_epoch2/run1_review_cache/captions.json')}
            check('SCST historical VALID top1 all5000',all(r['candidates'][0]['caption']==historical[r['coco_id']] for r in a['records']))
        summaries[stage]=dict(images=5000,candidates=25000,checkpoint=a['checkpoint'],decode_worker_seconds=[read(out/f'worker{r}.json')['seconds'] for r in (0,1)],CLIP_worker_seconds=[read(rerank/f'worker{r}.json')['seconds'] for r in (0,1)])
    check('shared refs',data['arms']['CE43']['references']==data['arms']['SCST2_43']['references'])
    split=split_ids([r['coco_id'] for r in data['arms']['CE43']['records']]);check('split2000/3000',len(split['TUNE'])==2000 and len(split['CHECK'])==3000 and not set(split['TUNE'])&set(split['CHECK']))
    shutil.copy2(bundle,HERE/'current_VALID_candidates.json.gz')
    result=dict(status='CAPTURE_COMPLETE_AUDITED_CPU_SWEEP_PENDING',date='2026-12-08',zip_sha256=inventory['zip_sha256'],bundle_sha256=receipt['sha256'],raw_sha256=receipt['raw_sha256'],capture_version=None,stages=summaries,checks_passed=len(checks),check_groups=dict(Counter(re.sub(r'/\d+$','/*',name) for name in checks)),models_run_locally=False,scorers_run_locally=False)
    (HERE/'CAPTURE_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Capture metadata/selection audit PASS',len(checks),'checks; no scorer/model. Summary',json.dumps(summaries))

if __name__=='__main__':main()
