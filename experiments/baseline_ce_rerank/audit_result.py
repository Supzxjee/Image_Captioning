"""Audit saved results and arithmetic only, no model/scorer execution."""
from pathlib import Path
import json,hashlib,math,csv
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/baseline_ce42_rr_review';Q=C/'TEST/rerank'
read=lambda p:json.loads(p.read_bytes())
r=read(C/'result.json');assert read(C/'run_status.json')['complete']
assert r==read(Q/'result.json') and r['status']=='BASELINE_CE188_SEED42_TEST_RERANK_COMPLETE'
assert r['checkpoint_sha256']==read(P/'ASSET.json')['checkpoint']==read(Q/'candidate_provenance.json')['checkpoint_sha256']
assert r['selector']==read(R/'.git/m2ce245/result.json')['selector']
expected=read(P/'BUILD.json')['source_sha256'];assert read(C/'source_receipt.json')==expected
for n,h in expected.items():assert hashlib.sha256((C/'source'/n).read_bytes()).hexdigest()==h
prior=read(R/'experiments/matched_visual_baseline/TEST_RESULT.json')['metrics']
for k,v in prior.items():assert abs(r['metrics']['decoder_rank0'][k]-v)<1e-7
rows=read(Q/'candidate_scores.json');assert len(rows)==len({x['coco_id'] for x in rows})==5000
chairs={}
for key in ['decoder_rank0','clip_object_fixed']:
 sent=read(Q/(key+'_chair_output.json'))['sentences'];chairs[key]={x['image_id']:x for x in sent}
 assert len(sent)==len(chairs[key])==5000
 m=r['metrics'][key];h=sum(len(x['mscoco_hallucinated_words']) for x in sent);g=sum(len(x['mscoco_generated_words']) for x in sent)
 assert m['CHAIRs']==sum(bool(x['mscoco_hallucinated_words']) for x in sent)/5000 and m['CHAIRi']==h/g
 recalled=sum(len(set(x['mscoco_gt_words'])&set(x['mscoco_generated_words'])) for x in sent)
 total=sum(len(set(x['mscoco_gt_words'])) for x in sent);assert m['Recall']==recalled/total
for row in rows:
 cs=row['candidates'];i=row['coco_id'];k=row['selected_rank']
 assert len(cs)==5 and max(range(5),key=lambda j:cs[j]['combined_score'])==k
 for x in cs:assert abs(x['combined_score']-(.3*x['decoder_score']+.4*x['clip_score_normalized']+.3*x['object_score']))<1e-12
 assert cs[0]['caption']==chairs['decoder_rank0'][i]['caption'] and cs[k]['caption']==chairs['clip_object_fixed'][i]['caption']
 assert set(chairs['decoder_rank0'][i]['mscoco_gt_words'])==set(chairs['clip_object_fixed'][i]['mscoco_gt_words'])
def mcnemar(first,second):
 assert set(first)==set(second)
 assert all(set(first[i]['mscoco_gt_words'])==set(second[i]['mscoco_gt_words']) for i in first)
 a={i for i in first if first[i]['mscoco_hallucinated_words']};b={i for i in second if second[i]['mscoco_hallucinated_words']}
 x,y=len(a-b),len(b-a);n=x+y
 return dict(repairs=x,new_flags=y,p_two_sided=min(1.,2*sum(math.comb(n,j) for j in range(min(x,y)+1))/2**n),adjusted=False)
within=mcnemar(chairs['decoder_rank0'],chairs['clip_object_fixed']);assert (within['repairs'],within['new_flags'])==(81,43)
other=read(R/'.git/m2ce245/result.json')
m2sent={x['image_id']:x for x in read(R/'.git/m2ce245/TEST/rerank/clip_object_fixed_chair_output.json')['sentences']}
between=mcnemar(chairs['clip_object_fixed'],m2sent)
zip_path=Path.home()/'Downloads/baseline_ce188_seed42_rerank_test5000_run1_review.zip'
result=dict(r,zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
 audit=dict(source_hashes=True,historical_control=True,candidates=25000,captions=10000,CHAIR_Recall_recomputed=True,selector_parity=True),
 McNemar_exact=dict(baseline_to_rerank=within,baseline_rerank_to_m2_rerank=between),evaluation_version='ducanh2403/2-vi-cai-kia-qua-nhieu/281')
(P/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
metrics=['BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi','Recall']
with (P/'COMPARISON.csv').open('w',encoding='utf-8-sig',newline='') as f:
 w=csv.DictWriter(f,fieldnames=['model']+metrics);w.writeheader()
 for name,m in [('Baseline',r['metrics']['decoder_rank0']),('Baseline + rerank',r['metrics']['clip_object_fixed']),('M2',other['metrics']['decoder_rank0']),('M2 + rerank',other['metrics']['clip_object_fixed'])]:
  w.writerow(dict(model=name,**{k:100*m[k] for k in metrics}))
print(json.dumps(result['McNemar_exact'],indent=2));print((P/'COMPARISON.csv').read_text(encoding='utf-8-sig'))
