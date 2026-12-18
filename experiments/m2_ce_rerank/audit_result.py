from pathlib import Path
import json,hashlib,math
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/m2ce245';Q=C/'TEST/rerank'
read=lambda f:json.loads(f.read_bytes())
r=read(C/'result.json');assert read(C/'run_status.json')['complete']
assert r['seed']==42 and r['CE_epoch']==9
assert r==read(Q/'result.json') and r['checkpoint_sha256']==read(Q/'candidate_provenance.json')['checkpoint_sha256']
rows=read(Q/'candidate_scores.json');assert len(rows)==len({x['coco_id'] for x in rows})==5000
chairs={}
for key in ['decoder_rank0','clip_object_fixed']:
 sent=read(Q/(key+'_chair_output.json'))['sentences'];chairs[key]={x['image_id']:x for x in sent}
 assert len(sent)==len(chairs[key])==5000
 m=r['metrics'][key];h=sum(len(x['mscoco_hallucinated_words']) for x in sent);g=sum(len(x['mscoco_generated_words']) for x in sent)
 assert m['CHAIRs']==sum(bool(x['mscoco_hallucinated_words']) for x in sent)/5000 and m['CHAIRi']==h/g
for row in rows:
 cs=row['candidates'];i=row['coco_id'];k=row['selected_rank']
 assert len(cs)==5 and max(range(5),key=lambda j:cs[j]['combined_score'])==k
 for x in cs:assert abs(x['combined_score']-(.3*x['decoder_score']+.4*x['clip_score_normalized']+.3*x['object_score']))<1e-12
 assert cs[0]['caption']==chairs['decoder_rank0'][i]['caption'] and cs[k]['caption']==chairs['clip_object_fixed'][i]['caption']
 assert set(chairs['decoder_rank0'][i]['mscoco_gt_words'])==set(chairs['clip_object_fixed'][i]['mscoco_gt_words'])
a,b=[{i for i,v in chairs[k].items() if v['mscoco_hallucinated_words']} for k in chairs]
x,y=len(a-b),len(b-a);assert (x,y)==(80,33)
p=min(1.,2*sum(math.comb(x+y,j) for j in range(min(x,y)+1))/2**(x+y))
result=dict(r,zip_sha256=hashlib.sha256(Path('C:/Users/leduc/Downloads/1512/m2_ce245_seed42_rerank_test5000_run1_review.zip').read_bytes()).hexdigest(),audit_checks='25000 combined scores,10000 captions,CHAIR aggregates,shared GT,source endpoint',McNemar_exact=dict(repairs=x,new_flags=y,p_two_sided=p,adjusted=False),evaluation_version=None)
(P/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS',p)
