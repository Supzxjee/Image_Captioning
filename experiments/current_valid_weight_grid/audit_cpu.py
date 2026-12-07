"""Replay saved score arithmetic only; never import/run official scorers or models."""
import csv,gzip,hashlib,json,math
from pathlib import Path
from weight_calibration_data import split_ids,grid,choose,chair_counts,metrics,fit,guards,accept,ORIGINAL

P=Path(__file__).resolve().parent; C=P/'cpu_review_cache'
def read(p):return json.loads(p.read_text(encoding='utf-8'))
checks={}
def check(name,ok):
    if not ok:raise AssertionError(name)
    checks[name]=True
def equal(a,b):
    if isinstance(a,dict):return a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,list):return len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    if isinstance(a,(int,float)):return math.isfinite(a) and math.isclose(a,b,rel_tol=1e-11,abs_tol=1e-12)
    return a==b
bundle_bytes=(P/'current_VALID_candidates.json.gz').read_bytes()
b= json.loads(gzip.decompress(bundle_bytes));receipt=read(C/'source_receipt.json');result=read(C/'sweep/result.json')
check('bundle_SHA',hashlib.sha256(bundle_bytes).hexdigest()==receipt['bundle_sha256']==result['bundle_sha256'])
check('raw_SHA',hashlib.sha256(gzip.decompress(bundle_bytes)).hexdigest()==receipt['raw_sha256'])
for name,h in receipt['source_sha256'].items():
    check('source_receipt_'+name,hashlib.sha256((C/'source'/name).read_bytes()).hexdigest()==h)
    check('source_current_'+name,(C/'source'/name).read_text()==(P/name).read_text())
check('complete_scope',read(C/'run_status.json')==dict(complete=True,models_run=False,training=False,test_used=False))
env=read(C/'environment.json');previous=read(P.parent/'beam_scst_epoch2/run1_review_cache/test/environment.json')
check('evaluator_hashes',all(previous['evaluator_files'][k]==v for k,v in env.items()))
rows={a:{r['coco_id']:r for r in v['records']} for a,v in b['arms'].items()};ids=list(rows['CE43'])
splits=read(C/'sweep/split.json');check('deterministic_split',splits==split_ids(ids))
chairs={};scores={}
for a in rows:
    chairs[a]={i:[None]*5 for i in ids}
    for rank in range(5):
        data=read(C/f'sweep/{a}_CHAIR_rank{rank}.json')['sentences']
        check(f'CHAIR_coverage_{a}_{rank}',len(data)==5000 and {r['image_id'] for r in data}==set(ids))
        check(f'CHAIR_caption_{a}_{rank}',all(r['caption']==rows[a][r['image_id']]['candidates'][rank]['caption'] for r in data))
        for r in data:chairs[a][r['image_id']][rank]=chair_counts(r)
    for split,subset in splits.items():
        x=read(C/f'sweep/{split}_{a}_CIDEr.json');scores[split,a]={int(i):v for i,v in x.items()}
        check(f'CIDEr_coverage_finite_{split}_{a}',set(scores[split,a])==set(subset) and all(len(v)==5 and all(math.isfinite(z) for z in v) for v in x.values()))
table=read(C/'sweep/tune_grid.json')
check('66_grid', [tuple(t['weights']) for t in table]==grid())
for item in table:
    for a in rows:
        replay=metrics(rows[a],scores['TUNE',a],chairs[a],splits['TUNE'],tuple(item['weights']))
        check(f'TUNE_replay_{a}_{item["weights"]}',equal(replay,{k:item['arms'][a][k] for k in replay}))
selected=fit(table);check('TUNE_fit',equal(selected,result['selected']))
lock=read(C/'sweep/selection_lock.json')
check('selection_lock',equal(lock['weights'],selected['weights']) and equal(lock['TUNE'],selected['arms']) and hashlib.sha256((C/'sweep/selection_lock.json').read_bytes()).hexdigest()==result['selection_lock_sha256'])
for policy,w in [('original',ORIGINAL),('proposed',tuple(selected['weights'])),('DO',(0,.5))]:
    for a in rows:
        replay=metrics(rows[a],scores['CHECK',a],chairs[a],splits['CHECK'],w)
        check(f'CHECK_replay_{policy}_{a}',equal(replay,{k:result['CHECK_'+policy][a][k] for k in replay}))
check('acceptance',result['accepted']==accept(result['CHECK_proposed'],result['CHECK_original']))
base=next(t['arms'] for t in table if tuple(t['weights'])==ORIGINAL)
eligible=[t['weights'] for t in table if guards(t['arms'],base)]
csvrows=list(csv.DictReader((C/'sweep/weight_grid_x100.csv').open(encoding='utf-8-sig')))
check('132_csv_rows',len(csvrows)==132)
for row in csvrows:
    item=next(t for t in table if equal(t['weights'],[float(row['C']),float(row['O'])]))
    m=item['arms'][row['arm']]
    check(f'csv_values_{row["arm"]}_{item["weights"]}',all(math.isclose(float(row[k]),100*m[v],abs_tol=1e-9) for k,v in [('CIDEr','CIDEr'),('BLEU4','BLEU_4'),('CHAIRs','CHAIRs'),('CHAIRi','CHAIRi'),('Recall','Recall')]) and (row['joint_eligible']=='True')==guards(item['arms'],base))
out=dict(status='AUDIT_PASS',source='ducanh3/notebook7bc83c4c76/229',source_confirmation='User version229; owner/slug continued context, not API verified',zip_sha256=read(C/'ZIP_INVENTORY.json')['zip_sha256'],checks_passed=len(checks),checks=checks,eligible_weights_C_O=eligible,result=result,official_scorers_run_locally=False,models_run_locally=False,limitations=['BLEU4 read and cross-checked between saved outputs, not recomputed','Saved CIDEr arithmetic replayed; official scorer not rerun','Retrospective VALID verification after historical TEST exposure; not initial selection evidence'])
(P/'CPU_RESULT_V229.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({'checks':len(checks),'eligible':eligible,'selected':selected['weights'],'accepted':result['accepted']},ensure_ascii=False))
