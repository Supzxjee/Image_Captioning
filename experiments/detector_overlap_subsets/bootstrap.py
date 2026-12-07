"""Paired bootstrap of saved scalars/counts only. No model or metric scorer."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
import csv
import hashlib
import json
from pathlib import Path
import platform
import time
import numpy as np

HERE=Path(__file__).resolve().parent
METRICS=('CIDEr_x100','CHAIRs_percent','CHAIRi_percent')
PAIRS={'CE43':('full_ce43_dc','full_ce43_dco'),'SCST43':('full_scst43_dc','full_scst43_dco')}
REPLICATES=100000


def features(rows):
    if rows.ndim!=3 or rows.shape[-1]!=3 or len(rows)==0 or not np.isfinite(rows).all():raise ValueError('Expected finite images x arms x 3')
    if (rows<0).any() or (rows[...,1]>rows[...,2]).any() or not np.equal(rows[...,1:],np.floor(rows[...,1:])).all():raise ValueError('Invalid CHAIR counts')
    return np.stack((rows[...,0],rows[...,1]>0,rows[...,1],rows[...,2]),axis=-1).reshape(len(rows),-1)


def weighted_statistics(matrix,weights,n):
    totals=(weights@matrix).reshape(len(weights),-1,4)
    if np.any(totals[...,3]<=0):raise ValueError('Zero CHAIRi denominator')
    return np.stack((totals[...,0]/n,totals[...,1]/n,totals[...,2]/totals[...,3]),axis=-1)*100


def resample(rows,replicates,seed,batch_size=64,progress=False):
    matrix=features(rows);n=len(rows)
    rng=np.random.Generator(np.random.PCG64(seed));draws=np.empty((replicates,rows.shape[1],3),np.float64)
    probabilities=np.full(n,1/n,dtype=np.float64)
    last=time.monotonic()
    for start in range(0,replicates,batch_size):
        size=min(batch_size,replicates-start)
        weights=rng.multinomial(n,probabilities,size=size)
        draws[start:start+size]=weighted_statistics(matrix,weights,n)
        if progress and time.monotonic()-last>20:
            print('CPU bootstrap',n,'images',start+size,'/',replicates,flush=True);last=time.monotonic()
    return draws


def interval(samples,adjusted=False):
    q=[.05/12,1-.05/12] if adjusted else [.025,.975]
    return np.quantile(samples,q,method='linear').tolist()


def load():
    manifest=json.loads((HERE/'INPUT_MANIFEST.json').read_bytes());path=HERE/'PAIRED_INPUT.csv'
    if hashlib.sha256(path.read_bytes()).hexdigest()!=manifest['input_sha256']:raise ValueError('Changed paired CSV')
    with path.open(encoding='utf-8',newline='') as stream:table=list(csv.DictReader(stream))
    ids=[int(r['coco_id']) for r in table]
    if len(ids)!=5000 or ids!=sorted(set(ids)):raise ValueError('Missing/duplicate/unordered IDs')
    arms=manifest['arms'];keys=('CIDEr','hallucinated_mentions','object_mentions')
    rows=np.array([[[float(r[a+'_'+k]) for k in keys] for a in arms] for r in table],dtype=np.float64)
    features(rows)
    for a,name in enumerate(arms):
        value=weighted_statistics(features(rows[:,a:a+1]),np.ones((1,5000)),5000)[0,0]
        expected=[manifest['sources'][name]['full_TEST_metrics'][k]*100 for k in ('CIDEr','CHAIRs','CHAIRi')]
        np.testing.assert_allclose(value,expected,rtol=0,atol=1e-9)
    return manifest,ids,np.array([r['detector_split'] for r in table]),rows


def main():
    began=time.monotonic();manifest,ids,labels,rows=load();arms=manifest['arms'];all_draws={};results={}
    for group,seed in [('val2017',20261207),('train2017',20261208)]:
        selected=rows[labels==group];n=len(selected)
        if n!=manifest['groups'][group]:raise ValueError('Wrong group size')
        point=weighted_statistics(features(selected),np.ones((1,n)),n)[0]
        print('CPU bootstrap starting',group,n,'images,',len(arms),'arms;',REPLICATES,'replicates',flush=True)
        draws=resample(selected,REPLICATES,seed,progress=True);all_draws[group]=draws
        metrics={}
        for a,name in enumerate(arms):
            metrics[name]={k:dict(point=float(point[a,j]),ci95_pointwise=interval(draws[:,a,j])) for j,k in enumerate(METRICS)}
            metrics[name]['counts']=dict(images=n,hallucinated_captions=int((selected[:,a,1]>0).sum()),hallucinated_mentions=int(selected[:,a,1].sum()),object_mentions=int(selected[:,a,2].sum()))
        comparisons={}
        for name,(dc,dco) in PAIRS.items():
            a,b=arms.index(dc),arms.index(dco);delta=draws[:,b]-draws[:,a]
            comparisons[name]={k:dict(difference=float(point[b,j]-point[a,j]),ci95_pointwise=interval(delta[:,j]),**({'ci99_1667_bonferroni_six':interval(delta[:,j],True)} if j==1 else {})) for j,k in enumerate(METRICS)}
            x,y=selected[:,a,1]>0,selected[:,b,1]>0
            comparisons[name]['paired_flags']=dict(DC_flagged_DCO_clear=int((x&~y).sum()),DC_clear_DCO_flagged=int((~x&y).sum()),both_flagged=int((x&y).sum()),both_clear=int((~x&~y).sum()))
        results[group]=dict(images=n,seed=seed,metrics=metrics,comparisons_DCO_minus_DC=comparisons)
        print('CPU bootstrap completed',group,flush=True)
    interactions={}
    for name,(dc,dco) in PAIRS.items():
        a,b=arms.index(dc),arms.index(dco)
        delta_train=all_draws['train2017'][:,b,1]-all_draws['train2017'][:,a,1]
        delta_val=all_draws['val2017'][:,b,1]-all_draws['val2017'][:,a,1]
        samples=delta_train-delta_val
        point=results['train2017']['comparisons_DCO_minus_DC'][name]['CHAIRs_percent']['difference']-results['val2017']['comparisons_DCO_minus_DC'][name]['CHAIRs_percent']['difference']
        interactions[name]=dict(difference_train_minus_val=float(point),ci95_pointwise=interval(samples),ci99_1667_bonferroni_six=interval(samples,True))
    result=dict(status='DETECTOR_OVERLAP_SUBSET_BOOTSTRAP_COMPLETE',date='2026-12-07',images=5000,arms=arms,replicates=REPLICATES,
        rng='PCG64; multinomial image counts equivalent to drawing n images with replacement',batch_size=64,CI='percentile; linear quantile',
        primary_family='Four stratum-specific O CHAIRs differences + two train-minus-val CHAIRs interactions',primary_family_size=6,
        adjusted_confidence_percent=100*(1-.05/6),differences='DCO minus DC; negative CHAIR favors O',
        groups=results,CHAIRs_interaction=interactions,input_sha256=manifest['input_sha256'],
        protocol_sha256=hashlib.sha256((HERE/'PROTOCOL.md').read_bytes()).hexdigest(),code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        python=platform.python_version(),numpy=np.__version__,CPU_statistics_seconds=time.monotonic()-began,
        model_inference=False,metric_scorers_run=False,Java_run=False,
        limits=['val2017 not in detector train2017 but used for detector validation; not completely clean.',
          'Saved CIDEr has original full-TEST reference IDF; no subgroup IDF fitting or scorer execution.',
          'Image bootstrap conditional on fixed checkpoints, candidates, scorers and split; not training-seed variance.',
          'Different subgroup composition confounds exposure association; no causal leakage-effect claim.',
          'Retrospective exposed TEST; pointwise95 intervals not simultaneous. Primary six-endpoint adjustment approximate.'])
    (HERE/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    with (HERE/'METRICS_BY_SPLIT.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['group','images','arm','label','seed','metric','point','ci95_low','ci95_high'])
        for group,data in results.items():
            for a in arms:
                for k in METRICS:
                    m=data['metrics'][a][k];writer.writerow([group,data['images'],a,manifest['sources'][a]['label'],manifest['sources'][a]['seed'],k,m['point'],*m['ci95_pointwise']])
    print(json.dumps(dict(status=result['status'],seconds=result['CPU_statistics_seconds'],O_effects={g:v['comparisons_DCO_minus_DC'] for g,v in results.items()},interactions=interactions),ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
