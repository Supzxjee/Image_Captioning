"""Paired CHAIR flags + exact binomial arithmetic, no model/scorer execution."""
from pathlib import Path
import csv,hashlib,json,math
from fractions import Fraction
P=Path(__file__).resolve().parent;R=P.parents[1]
def read(p):return json.loads(p.read_bytes())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exact(b,c):
    n=b+c
    if not n:return 1.
    return min(1.,float(Fraction(2*sum(math.comb(n,k) for k in range(min(b,c)+1)),2**n)))
def holm(rows):
    acc=0
    for i,r in enumerate(sorted(rows,key=lambda x:x['p_exact'])):
        acc=max(acc,(len(rows)-i)*r['p_exact']);r['p_Holm']=min(1.,acc)
    return rows
checks=[]
def check(n,v):
    assert v,n
    checks.append(n)
before=P/'baseline43_scst_v18_cache/TEST_epoch2/chair_output.json'
after=P.parent/'beam_scst_epoch2/run1_review_cache/test/rerank/decoder_rank0_chair_output.json'
a=read(before)['sentences'];b=read(after)['sentences'];aa={r['image_id']:r for r in a};bb={r['image_id']:r for r in b}
check('5000 unique same IDs',len(a)==len(b)==len(aa)==len(bb)==5000 and set(aa)==set(bb))
check('same per-image supported GT classes',all(set(aa[k]['mscoco_gt_words'])==set(bb[k]['mscoco_gt_words']) for k in aa))
cells=dict(both_flagged=0,b=0,c=0,both_clear=0);changed=[]
for k in sorted(aa):
    x=bool(aa[k]['mscoco_hallucinated_words']);y=bool(bb[k]['mscoco_hallucinated_words'])
    key='both_flagged' if x and y else 'b' if x else 'c' if y else 'both_clear'
    cells[key]+=1
    if key in ('b','c'):changed.append(dict(coco_id=k,transition=key))
check('four cells sum',sum(cells.values())==5000)
check('historical flagged counts',cells['both_flagged']+cells['b']==360 and cells['both_flagged']+cells['c']==271)
check('net flagged reduction',cells['b']-cells['c']==89)
raw=exact(cells['b'],cells['c']);n=cells['b']+cells['c'];term=math.ldexp(1.,-n);total=term
for k in range(1,min(cells['b'],cells['c'])+1):term*=((n-k+1)/k);total+=term
check('independent binomial recurrence',abs(raw-min(1.,2*total))<1e-18)
for x,y,v in [(0,0,1),(1,0,1),(5,0,.0625),(0,5,.0625),(2,2,1)]:check('exact fixture '+str((x,y)),exact(x,y)==v)
prior=R/'docs/manuscript_vi_2026-12-09_rcpcap_v22/HOLM_FAMILY_FIVE.json'
rows=read(prior)['rows']
for r in rows:check('prior raw p unchanged '+r['comparison'],abs(exact(r['b'],r['c'])-r['p_exact'])<1e-15)
new=dict(comparison='Baseline–RCP-Cap SCST2',b=cells['b'],c=cells['c'],p_exact=raw)
rows=holm(rows+[new])
check('six comparisons significant',len(rows)==6 and all(0<=r['p_exact']<=r['p_Holm']<.05 for r in rows))
sorted_p=sorted(rows,key=lambda x:x['p_exact'])
check('Holm adjusted monotone',all(a['p_Holm']<=b['p_Holm'] for a,b in zip(sorted_p,sorted_p[1:])))
base=P/'baseline43_scst_v18_cache/TEST_epoch2';workers=[read(base/f'worker{i}.json') for i in [0,1]]
check('timing workers complete5000',all(w['complete'] and not w['training'] for w in workers) and sum(w['images'] for w in workers)==5000)
timing=dict(worker_max_seconds=max(w['seconds'] for w in workers),worker_seconds=[w['seconds'] for w in workers],amortized_ms_per_image=max(w['seconds'] for w in workers)/5000*1000,scope='User-run worker wall includes checkpoint/data loading, beam decoding, teacher-forced NLL and synchronization; not isolated decoder latency.',paired_controlled_speed_benchmark=False)
baseline_CE=read(P/'SEED43_RUN1_RESULTS.json')['baseline43']['metrics']['8']['CHAIRs']
baseline_SCST=read(P/'BASELINE_SCST43_V18_RESULT.json')['VALID']['VALID_epoch2']['metrics']['CHAIRs']
rcp_CE=read(P.parent/'clip_patch_baseline/CSA_PER_CAPTION_H5_SEED43_FULL_XE10_RESULT.json')['result']['metrics_by_epoch']['8']['CHAIRs']
rcp_SCST=read(P.parent/'beam_scst_epoch2/RUN1_RESULT.json')['VALID']['metrics']['CHAIRs']
check('VALID increases equal1.42pp',abs((baseline_SCST-baseline_CE)*100-1.42)<1e-12 and abs((rcp_SCST-rcp_CE)*100-1.42)<1e-12)
out=dict(date='2026-12-09',status='COMPLETE',comparison='Cơ sở SCST2 → RCP-Cap SCST2; both top1; CE43/SCST4342',images=5000,cells=cells,p_exact=raw,p_Holm=new['p_Holm'],CHAIRs_before_percent=7.2,CHAIRs_after_percent=5.42,delta_pp=-1.78,Holm_family=rows,Holm_scope='Six manuscript comparisons specified after observing results; editorial amendment, not pre-registration.',timing=timing,interpretation='Do not claim a smaller SCST hallucination increase: Baseline CE43 TEST unavailable, while VALID increases are equal1.42pp.',checks=checks,checks_count=len(checks),sources={str(p.relative_to(R)).replace('\\','/'):sha(p) for p in [before,after,prior,base/'worker0.json',base/'worker1.json']},model_or_scorer_execution=False)
(P/'SCST43_MCNEMAR_HOLM6_RESULT.json').write_text(json.dumps(out,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
with (P/'SCST43_MCNEMAR_CHANGED_IDS.csv').open('w',encoding='utf-8-sig',newline='') as f:
    w=csv.DictWriter(f,fieldnames=['coco_id','transition']);w.writeheader();w.writerows(changed)
print(json.dumps(dict(cells=cells,p_exact=raw,p_Holm=new['p_Holm'],timing_ms=timing['amortized_ms_per_image'],checks=len(checks),family=rows),ensure_ascii=False,indent=2))
