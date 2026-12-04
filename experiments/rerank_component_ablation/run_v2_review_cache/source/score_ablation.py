"""USER-RUN CPU metrics on selected text, with exact historical controls."""
import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys
from ablation_data import read,save,sha,prepare,verify_selection,POLICIES,METRICS
import cpu_common as cpu
from saved_quality_data import chair_counts

CHAIR_BASE='https://raw.githubusercontent.com/Maxlinn/CHAIR-metric-standalone/4087a26211aa2339b9a76307cb8f0321ef691d0a/'
CHAIR_SHA={'chair.py':'98728cd2b7fb8b97420b5f3bf14789dcad1d7d980de9c089b82856217387770d','chair.pkl':'73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3'}

def environment(out,source):
    cpu.environment(out)
    actual=read(out/'environment.json')['evaluator_files'];expected=read(source)['historical_environment']['evaluator_files']
    if any(actual.get(k)!=v for k,v in expected.items()):raise ValueError('Historical evaluator source/JAR differs')
    folder=out/'assets/chair';folder.mkdir()
    for name,digest in CHAIR_SHA.items():
        cpu.download(CHAIR_BASE+name,folder/name)
        if sha(folder/name)!=digest:raise ValueError('Changed pinned CHAIR asset')
    save(out/'evaluator_replay_receipt.json',dict(passed=True,expected_files=expected,chair_sha256=CHAIR_SHA))
    print('Pinned CPU evaluator assets match original source202.',flush=True)

def tokenize(out,source):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    receipt=verify_selection(out,source);tokenizer=PTBTokenizer()
    refs=read(out/'references.json');reference=tokenizer.tokenize({r['coco_id']:[dict(caption=t) for t in r['references']] for r in refs})
    save(out/'references_ptb.json',reference)
    for policy in POLICIES:
        rows=read(out/(policy+'_captions.json'))
        save(out/(policy+'_ptb.json'),tokenizer.tokenize({r['coco_id']:[dict(caption=r['caption'])] for r in rows}))
    save(out/'tokenization_receipt.json',dict(selection=receipt,files_sha256={p.name:sha(p) for p in out.glob('*_ptb.json')}))

def metric_inputs(out,source,policy):
    verify_selection(out,source);tokenized=read(out/'tokenization_receipt.json')
    for name,h in tokenized['files_sha256'].items():
        if sha(out/name)!=h:raise ValueError('Changed tokenized input')
    refs=read(out/'references_ptb.json');hyp=read(out/(policy+'_ptb.json'))
    if len(refs)!=5000 or set(hyp)!=set(refs):raise ValueError('Incomplete metric cohort')
    return refs,hyp,tokenized['files_sha256']

def score(out,source,mode):
    historical=read(source)['historical_metrics']
    for policy in POLICIES if mode in ('basic','chair') else ('DC',):
        print('CPU scoring',policy,mode,flush=True)
        refs,hyp,seals=metric_inputs(out,source,policy)
        if mode=='basic':
            from pycocoevalcap.bleu.bleu import Bleu
            from pycocoevalcap.cider.cider import Cider
            from pycocoevalcap.rouge.rouge import Rouge
            bleu,_=Bleu(4).compute_score(refs,hyp);cider,per=Cider().compute_score(refs,hyp);rouge,_=Rouge().compute_score(refs,hyp)
            metrics=dict(BLEU_1=float(bleu[0]),BLEU_4=float(bleu[3]),CIDEr=cpu.checked_point(cider,5000,per),ROUGE_L=float(rouge))
            save(out/(policy+'_cider_per_image.json'),[dict(coco_id=int(i),CIDEr=float(v)) for i,v in zip(refs,per)])
        elif mode=='chair':
            rows=read(out/(policy+'_captions.json'));cap_file=out/(policy+'_chair_input.json');scored=out/(policy+'_chair_output.json')
            save(cap_file,[dict(image_id=r['coco_id'],caption=r['caption']) for r in rows])
            chair=out/'assets/chair'
            subprocess.run([sys.executable,str(chair/'chair.py'),'--cap_file',str(cap_file),'--cache',str(chair/'chair.pkl'),'--save_path',str(scored)],cwd=chair,check=True,timeout=900)
            metrics,counts=chair_counts(read(scored),rows);metrics={k:metrics[k] for k in ('CHAIRs','CHAIRi')}
            save(out/(policy+'_chair_counts.json'),counts)
        elif mode in ('meteor','spice'):
            if mode=='meteor':
                from pycocoevalcap.meteor.meteor import Meteor
                scorer=Meteor()
            else:
                from pycocoevalcap.spice.spice import Spice
                scorer=Spice()
            try:point,per=scorer.compute_score(refs,hyp);metrics={mode.upper():cpu.checked_point(point,5000,per)}
            finally:del scorer
        else:raise ValueError(mode)
        if not all(math.isfinite(v) for v in metrics.values()):raise ValueError('Nonfinite metric')
        if policy in ('D','DCO'):
            for k,v in metrics.items():
                if abs(v-historical[policy][k])>1e-7:raise ValueError('Historical metric replay differs '+policy+'/'+k)
        save(out/(policy+'_'+mode+'.json'),dict(images=5000,metrics=metrics,input_sha256=seals))

def combine(out,source):
    receipt=verify_selection(out,source);snapshot=read(source);points={}
    replay=read(out/'evaluator_replay_receipt.json')
    if not replay['passed'] or replay['expected_files']!=snapshot['historical_environment']['evaluator_files'] or replay['chair_sha256']!=CHAIR_SHA or not read(out/'smoke.json')['passed']:raise ValueError('Missing evaluator verification')
    expected_seals=read(out/'tokenization_receipt.json')['files_sha256']
    for name,h in expected_seals.items():
        if sha(out/name)!=h:raise ValueError('Changed tokenized input')
    for policy in POLICIES:
        metrics={}
        for mode in ('basic','chair')+(('meteor','spice') if policy=='DC' else ()):
            phase=read(out/(policy+'_'+mode+'.json'))
            if phase['images']!=5000 or phase['input_sha256']!=expected_seals:raise ValueError('Incomplete or changed metric phase')
            metrics.update(phase['metrics'])
        if policy in ('D','DCO') and any(abs(v-snapshot['historical_metrics'][policy][k])>1e-7 for k,v in metrics.items()):raise ValueError('Changed historical metric replay')
        if policy!='DC':
            for k in ('METEOR','SPICE'):metrics[k]=snapshot['historical_metrics'][policy][k]
        if set(metrics)!=set(METRICS) or any(not math.isfinite(v) for v in metrics.values()):raise ValueError('Need all eight metrics')
        points[policy]=metrics
    result=dict(status='SCST2_RERANK_COMPONENT_ABLATION_COMPLETE',images=5000,checkpoint_sha256=receipt['checkpoint_sha256'],source_version=receipt['source_version'],seed=43,SCST_epochs=2,
        metrics=points,display_x100={p:{k:v*100 for k,v in m.items()} for p,m in points.items()},
        provenance=dict(newly_scored='All eight DC metrics; basic+CHAIR controls D/DCO replayed',reused='Exact historical D/DCO METEOR/SPICE after source/caption/evaluator verification'),
        weights=dict(D=[1,0,0],DC=[3/7,4/7,0],DCO=[.3,.4,.3]),input_receipt=receipt,training=False,caption_inference=False,CLIP_inference=False,test_tuning=False,
        limits=['One fixed Full seed43 checkpoint/candidate pool; not training-seed variance.','Historical TEST exposure; retrospective component analysis, no untouched TEST claim.','O is a detector heuristic, CHAIR is an object-category metric, neither verifies relation/attribute truth.'])
    save(out/'result.json',result)
    with (out/'metrics_x100.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=['policy',*METRICS]);writer.writeheader()
        for p,m in result['display_x100'].items():writer.writerow(dict(policy=p,**m))
    print('COMPLETE',result['display_x100'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=('prepare','environment','smoke','tokenize','basic','meteor','spice','chair','combine'));parser.add_argument('--output',type=Path,required=True);parser.add_argument('--snapshot',type=Path,required=True)
    a=parser.parse_args();out=a.output.resolve();source=a.snapshot.resolve()
    if a.mode=='prepare':prepare(source,out)
    elif a.mode=='environment':environment(out,source)
    else:
        cpu.java_path(out)
        if a.mode=='smoke':cpu.smoke(out)
        elif a.mode=='tokenize':tokenize(out,source)
        elif a.mode=='combine':combine(out,source)
        else:score(out,source,a.mode)
