"""USER-RUN CPU sweep after exact capture source is received; no neural model."""
import argparse,csv,gzip,hashlib,json,pickle
from pathlib import Path
from weight_calibration_data import ORIGINAL,split_ids,grid,choose,chair_counts,metrics,fit,accept,guards,mean_cider

def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def guard_failures(candidate,baseline):
    answer={}
    for arm,b in baseline.items():
        m=candidate[arm];failed=[]
        for key in ('CIDEr','Recall'):
            if m[key]<b[key]-1e-12:failed.append(key+' decreases')
        for key in ('CHAIRs','CHAIRi'):
            if m[key]>b[key]+1e-12:failed.append(key+' increases')
        answer[arm]=failed
    return answer
def run(a):
    packed=a.bundle.read_bytes()
    if hashlib.sha256(packed).hexdigest()!=a.sha256:raise ValueError('Changed capture bundle; pin actual reviewed SHA')
    bundle=json.loads(gzip.decompress(packed));arms=bundle['arms']
    if bundle['schema']!='current_VALID5000_candidates_v1' or bundle['test_used'] or set(arms)!={'CE43','SCST2_43'}:raise ValueError('Wrong scope')
    expected={'CE43':'a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5','SCST2_43':'5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'}
    if any(arms[s]['checkpoint']['sha256']!=h for s,h in expected.items()):raise ValueError('Wrong checkpoint')
    ids=[r['coco_id'] for r in arms['CE43']['records']];splits=split_ids(ids)
    if any(set(ids)!={r['coco_id'] for r in x['records']} or len(x['records'])!=5000 for x in arms.values()):raise ValueError('Cohort mismatch')
    a.output.mkdir(exist_ok=False);save(a.output/'split.json',splits)
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.bleu.bleu import Bleu
    import chair
    globals()['CHAIR']=chair.CHAIR
    if hashlib.sha256(a.chair_cache.read_bytes()).hexdigest()!='73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3':raise ValueError('Wrong CHAIR cache')
    with a.chair_cache.open('rb') as f:evaluator=pickle.load(f)
    tokenizer=PTBTokenizer();refs={};hyps={};chairs={};rows={}
    for arm,data in arms.items():
        if data['references']!=arms['CE43']['references']:raise ValueError('References differ')
        rows[arm]={r['coco_id']:r for r in data['records']};chairs[arm]={i:[None]*5 for i in ids}
        refs[arm]=tokenizer.tokenize({r['coco_id']:[dict(caption=s) for s in r['references']] for r in data['references']});hyps[arm]=[]
        if any(choose(r,ORIGINAL)!=r['selected_rank'] for r in data['records']):raise ValueError('Original selector replay')
        for rank in range(5):
            print('CPU CHAIR',arm,rank,flush=True)
            caps=[dict(image_id=i,caption=rows[arm][i]['candidates'][rank]['caption']) for i in ids]
            hyps[arm].append(tokenizer.tokenize({r['image_id']:[dict(caption=r['caption'])] for r in caps}))
            p=a.output/'chair_input.json';save(p,caps);raw=evaluator.compute_chair(str(p),'image_id','caption')
            save(a.output/f'{arm}_CHAIR_rank{rank}.json',raw)
            if len(raw['sentences'])!=5000 or {r['image_id'] for r in raw['sentences']}!=set(ids):raise ValueError('CHAIR cohort')
            for r in raw['sentences']:
                if r['caption']!=rows[arm][r['image_id']]['candidates'][rank]['caption']:raise ValueError('CHAIR caption')
                chairs[arm][r['image_id']][rank]=chair_counts(r)
    def score_split(name):
        subset=splits[name];scores={}
        for arm in arms:
            scores[arm]={i:[None]*5 for i in subset};ref={i:refs[arm][i] for i in subset}
            for rank in range(5):
                _,per=Cider().compute_score(ref,{i:hyps[arm][rank][i] for i in subset})
                for i,v in zip(ref,per):scores[arm][i][rank]=float(v)
            save(a.output/f'{name}_{arm}_CIDEr.json',scores[arm])
        def aggregate(w):
            answer={}
            for arm in arms:
                m=metrics(rows[arm],scores[arm],chairs[arm],subset,w)
                hyp={i:hyps[arm][choose(rows[arm][i],w)][i] for i in subset}
                bleu,_=Bleu(4).compute_score({i:refs[arm][i] for i in subset},hyp);m['BLEU_4']=float(bleu[3]);answer[arm]=m
            return answer
        return aggregate
    tune=score_split('TUNE');table=[dict(weights=list(w),arms=tune(w)) for w in grid()]
    save(a.output/'tune_grid.json',table);selected=fit(table)
    save(a.output/'selection_lock.json',dict(weights=selected['weights'],TUNE=selected['arms'],bundle_sha256=a.sha256,TEST_used=False))
    # Only now compute CHECK; never select another candidate from CHECK.
    check=score_split('CHECK');base=check(ORIGINAL);proposal=check(tuple(selected['weights']));do=check((0,.5))
    baseline=next(x['arms'] for x in table if tuple(x['weights'])==ORIGINAL)
    tune_do=next(x['arms'] for x in table if tuple(x['weights'])==(0,.5))
    save(a.output/'result.json',dict(status='CURRENT_VALID_WEIGHT_SWEEP_COMPLETE',selected=selected,accepted=accept(proposal,base),retained_weights=selected['weights'] if accept(proposal,base) else ORIGINAL,CHECK_original=base,CHECK_proposed=proposal,CHECK_DO=do,TUNE_DO=tune_do,TUNE_DO_guard_failures=guard_failures(tune_do,baseline),CHECK_DO_guard_failures=guard_failures(do,base),TUNE_unconstrained_best=max(table,key=lambda x:mean_cider(x['arms'])),test_used=False,retrospective_validation=True,selection_lock_sha256=hashlib.sha256((a.output/'selection_lock.json').read_bytes()).hexdigest(),bundle_sha256=a.sha256))
    with (a.output/'weight_grid_x100.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['split','arm','D','C','O','CIDEr','BLEU4','CHAIRs','CHAIRi','Recall','joint_eligible','failed_guards_for_arm'])
        for item in table:
            c,o=item['weights']
            failures=guard_failures(item['arms'],baseline)
            for arm,m in item['arms'].items():w.writerow(['TUNE',arm,round(1-c-o,10),c,o,*[100*m[k] for k in ('CIDEr','BLEU_4','CHAIRs','CHAIRi','Recall')],guards(item['arms'],baseline),' | '.join(failures[arm])])
    with (a.output/'CHECK_comparison_x100.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['policy','arm','D','C','O','CIDEr','BLEU4','CHAIRs','CHAIRi','Recall'])
        for label,weights,groups in [('original',ORIGINAL,base),('selected',selected['weights'],proposal),('DO',(0,.5),do)]:
            c,o=weights
            for arm,m in groups.items():w.writerow([label,arm,round(1-c-o,10),c,o,*[100*m[k] for k in ('CIDEr','BLEU_4','CHAIRs','CHAIRi','Recall')]])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('bundle','chair-cache','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--sha256',required=True);run(p.parse_args())
