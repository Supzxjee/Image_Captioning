from pathlib import Path
import json,hashlib,math
P=Path('experiments/m2_ce_rerank');C=Path('.git/m2ce42seven');A=C/'M2_CE42'
read=lambda p:json.loads(p.read_bytes())
r=read(C/'result.json');old=read(P/'RESULT.json')
for m in old['metrics'].values():m['object_mentions']=m['counts']['object_mentions']/m['counts']['images']
assert read(C/'run_status.json')['complete'] and r['checkpoint']==old['checkpoint_sha256']
assert hashlib.sha256((C/'input_snapshot.json').read_bytes()).hexdigest()==r['snapshot_sha256']
snapshot=read(C/'input_snapshot.json')['stages']['M2_CE42'];lookup={x['coco_id']:x for x in snapshot['rows']}
report={};flags={}
for policy,m in r['metrics']['M2_CE42'].items():
 caps=read(A/(policy+'_captions.json'));sent=read(A/(policy+'_chair.json'))['sentences']
 assert len(caps)==len(sent)==5000
 assert {x['image_id'] for x in sent}==set(lookup)
 chosen={i:x['captions'][x['ranks'][list(r['weights']).index(policy)]] for i,x in lookup.items()}
 assert all(x['caption']==chosen[x['image_id']] for x in caps+sent)
 flags[policy]={x['image_id'] for x in sent if x['mscoco_hallucinated_words']}
 h=sum(len(x['mscoco_hallucinated_words']) for x in sent);g=sum(len(x['mscoco_generated_words']) for x in sent)
 assert m['CHAIRs']==len(flags[policy])/5000 and m['CHAIRi']==h/g
 recalled=sum(len(set(x['mscoco_gt_words'])&set(x['mscoco_generated_words'])) for x in sent)
 reference=sum(len(set(x['mscoco_gt_words'])) for x in sent)
 report[policy]=dict(m,object_mentions=g/5000,Recall=recalled/reference,flags=len(flags[policy]))
for policy,key in [('D','decoder_rank0'),('DCO','clip_object_fixed')]:
 for k,v in r['metrics']['M2_CE42'][policy].items():assert v==old['metrics'][key][k]
b=len(flags['DC']-flags['DCO']);c=len(flags['DCO']-flags['DC']);n=b+c
p=min(1.,2*sum(math.comb(n,j) for j in range(min(b,c)+1))/2**n)
out=dict(zip_sha256=hashlib.sha256(Path('C:/Users/leduc/Downloads/1512/m2_ce42_seven_cpu_review.zip').read_bytes()).hexdigest(),checkpoint=r['checkpoint'],metrics=report,DC_to_DCO=dict(repairs=b,new_flags=c,p_exact_two_sided=p,correction='unadjusted exploratory test'),checks='35000 captions, 7 CHAIR aggregates, snapshot SHA, D/DCO match',source_version=None)
(P/'SEVEN_RESULT.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
