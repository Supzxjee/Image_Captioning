"""Frozen-candidate selection/validation. Standard library only; no model or metric imports."""
import hashlib
import json
import math
from pathlib import Path
from captioning.multiscore_reranking import rerank_multiscore,_minmax

POLICIES=('D','DC','DCO')
METRICS=('BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi')
CHECKPOINT='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
VERSION='ducanh3/notebook7bc83c4c76/202'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_suffix('.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8');temp.replace(p)

def select(row,policy):
    if policy not in POLICIES:raise ValueError('Unknown locked policy')
    candidates=row['candidates'];clip=row['clipscore'];detected=row['detected']
    if len(candidates)!=5 or len(clip)!=5:raise ValueError('Need exact five candidates/scores')
    if any(not isinstance(c['caption'],str) or not c['caption'].strip() or type(c['logprob']) not in (int,float) or not math.isfinite(c['logprob']) for c in candidates):raise ValueError('Malformed candidate')
    if any(type(v) not in (int,float) or not math.isfinite(v) for v in clip):raise ValueError('Nonfinite CLIP score')
    if any(not isinstance(k,str) or type(v) not in (int,float) or not math.isfinite(v) or not .5<=v<=1 for k,v in detected.items()):raise ValueError('Invalid frozen detections')
    # Zero-weight object terms need no alias extraction. Same normalization/tie as original.
    if policy in ('D','DC'):
        cw=0. if policy=='D' else 4/7
        language_scores=_minmax([c['logprob'] for c in candidates]);clip_scores=_minmax(clip)
        rank=max(range(5),key=lambda i:((1.-cw)*language_scores[i]+cw*clip_scores[i],-i))
        return rank,candidates[rank]['caption']
    record={'coco_id':row['coco_id'],'candidates':[dict(c,clipscore=s) for c,s in zip(candidates,clip)]}
    # Omitting O preserves D:C=3:4, rather than transferring O's .3 to decoder.
    cw,ow={'D':(0.,0.),'DC':(4/7,0.),'DCO':(.4,.3)}[policy]
    selected,_=rerank_multiscore(record,detected,cw,ow,hallucination_penalty=1.)
    return selected['original_rank'],selected['caption']

def validate(snapshot,images=5000):
    if snapshot['source_version']!=VERSION or snapshot['checkpoint_sha256']!=CHECKPOINT or snapshot['seed']!=43 or snapshot['SCST_epochs']!=2:raise ValueError('Wrong frozen source')
    rows=snapshot['rows'];refs=snapshot['references'];ids=[r['coco_id'] for r in rows]
    if len(rows)!=images or len(set(ids))!=images or any(type(i)!=int for i in ids):raise ValueError('Missing/duplicate/foreign image IDs')
    if len(refs)!=images or {r['coco_id'] for r in refs}!=set(ids):raise ValueError('Reference/candidate cohort mismatch')
    if any(len(r['references'])<5 or any(not isinstance(t,str) or not t.strip() for t in r['references']) for r in refs):raise ValueError('Invalid reference set')
    for row in rows:
        d,dcap=select(row,'D');full,fcap=select(row,'DCO')
        if d!=0 or dcap!=row['expected_D'] or full!=row['expected_DCO_rank'] or fcap!=row['expected_DCO']:raise ValueError('Historical caption/rank replay differs: '+str(row['coco_id']))
    for p in ('D','DCO'):
        metrics=snapshot['historical_metrics'][p]
        if not set(METRICS)<=set(metrics) or any(not math.isfinite(metrics[k]) for k in METRICS):raise ValueError('Missing historical metrics')
    return True

def prepare(source,out):
    snapshot=read(source);validate(snapshot);out=Path(out)
    save(out/'references.json',snapshot['references'])
    for policy in POLICIES:
        chosen=[]
        for row in snapshot['rows']:
            rank,caption=select(row,policy);chosen.append(dict(coco_id=row['coco_id'],caption=caption,selected_rank=rank))
        save(out/(policy+'_captions.json'),chosen)
    names=['references.json']+[p+'_captions.json' for p in POLICIES]
    seal=dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT,snapshot_sha256=sha(source),images=5000,candidates=25000,
        files_sha256={n:sha(out/n) for n in names},training=False,caption_inference=False,CLIP_inference=False,test_tuning=False,prior_TEST_exposure=True)
    save(out/'selection_receipt.json',seal)
    print('Exact D/DCO historical replay PASS; three locked policies selected, no metrics run.',flush=True)

def verify_selection(out,source):
    out=Path(out);receipt=read(out/'selection_receipt.json')
    if receipt['snapshot_sha256']!=sha(source) or receipt['images']!=5000 or receipt['source_version']!=VERSION or receipt['checkpoint_sha256']!=CHECKPOINT:raise ValueError('Changed selection source')
    for name,h in receipt['files_sha256'].items():
        if sha(out/name)!=h:raise ValueError('Changed selected captions/references '+name)
    return receipt
