"""Audit user-saved TEST/RR values, source hashes and paired flags only."""
from pathlib import Path
import json,hashlib,math,statistics,csv
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/m2_ce44_test_rr_v2';Q=C/'rerank'
read=lambda p:json.loads(p.read_bytes())
r=read(C/'result.json');top=read(C/'top1_result.json');assert read(C/'run_status.json')['complete']
assert r==read(Q/'result.json') and r['seed']==44 and r['CE_epoch']==7
assert r['checkpoint_sha256']==read(R/'experiments/m2_seed44_resume247/RESULT.json')['checkpoint_sha256']
assert r['checkpoint_sha256']==read(Q/'candidate_provenance.json')['checkpoint_sha256']
search=read(C/'checkpoint_search.json');assert search['matches']>=1 and search['expected_sha256']==r['checkpoint_sha256']
assert any(x['path']==search['selected'] and x['sha256']==r['checkpoint_sha256'] for x in search['files'])
expected=read(P/'BUILD.json')['payload_sha256'];assert read(C/'source_receipt.json')['sha256']==expected
for n,h in expected.items():assert hashlib.sha256((C/'source'/n).read_bytes()).hexdigest()==h
for k,v in top['metrics'].items():assert abs(r['metrics']['decoder_rank0'][k]-v)<1e-7
rows=read(Q/'candidate_scores.json');assert len(rows)==len({x['coco_id'] for x in rows})==5000
chairs={};cidervectors={}
for key in ['decoder_rank0','clip_object_fixed']:
 sent=read(Q/(key+'_chair_output.json'))['sentences'];chairs[key]={x['image_id']:x for x in sent}
 assert len(sent)==len(chairs[key])==5000
 m=r['metrics'][key];h=sum(len(x['mscoco_hallucinated_words']) for x in sent);g=sum(len(x['mscoco_generated_words']) for x in sent)
 assert m['CHAIRs']==sum(bool(x['mscoco_hallucinated_words']) for x in sent)/5000 and m['CHAIRi']==h/g
 assert m['Recall']==sum(len(set(x['mscoco_gt_words'])&set(x['mscoco_generated_words'])) for x in sent)/sum(len(set(x['mscoco_gt_words'])) for x in sent)
 per=read(Q/(key+'_cider_per_image.json'));assert len(per)==5000 and abs(statistics.mean(x['CIDEr'] for x in per)-m['CIDEr'])<1e-12
 cidervectors[key]=per
for row in rows:
 cs=row['candidates'];i=row['coco_id'];k=row['selected_rank'];assert len(cs)==5
 assert max(range(5),key=lambda j:cs[j]['combined_score'])==k
 for c in cs:assert abs(c['combined_score']-(.3*c['decoder_score']+.4*c['clip_score_normalized']+.3*c['object_score']))<1e-12
 assert cs[0]['caption']==chairs['decoder_rank0'][i]['caption'] and cs[k]['caption']==chairs['clip_object_fixed'][i]['caption']
 assert set(chairs['decoder_rank0'][i]['mscoco_gt_words'])==set(chairs['clip_object_fixed'][i]['mscoco_gt_words'])
a={i for i,v in chairs['decoder_rank0'].items() if v['mscoco_hallucinated_words']};b={i for i,v in chairs['clip_object_fixed'].items() if v['mscoco_hallucinated_words']}
x,y=len(a-b),len(b-a);assert (x,y)==(86,30)
p=min(1.,2*sum(math.comb(x+y,j) for j in range(min(x,y)+1))/2**(x+y))
seed42=read(R/'experiments/m2_ce_rerank/RESULT.json');assert r['selector']==seed42['selector']
zip_path=Path.home()/'Downloads/2512/m2_ce44_v250_test5000_rerank_v2_run1_review.zip'
result=dict(r,zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),evaluation_version=None,
 audit=dict(source_hashes=True,checkpoint_search=True,top1_replay=True,candidates=25000,captions=10000,CHAIR_Recall=True,CIDEr_perimage_means=True,shared_GT=True),
 McNemar_exact=dict(repairs=x,new_flags=y,p_two_sided=p,adjusted=False))
(P/'RESULT.json').write_text(json.dumps(result,indent=2))
metrics=['BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi','Recall']
with (P/'SEED42_44_TEST.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['seed','policy']+metrics);w.writeheader()
 for seed,d in [(42,seed42),(44,r)]:
  for policy,m in d['metrics'].items():w.writerow(dict(seed=seed,policy=policy,**{k:100*m[k] for k in metrics}))
print('PASS',json.dumps(result['McNemar_exact']));print((P/'SEED42_44_TEST.csv').read_text(encoding='utf-8-sig'))
