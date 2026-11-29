"""USER-RUN CPU metrics on saved VALID captions; no model imports or inference."""
import argparse
from pathlib import Path
import subprocess
import sys
import numpy as np
from real_bank_data import read,save,sha
from saved_quality_data import check_rows,chair_counts
from pilot_data import validate_cohort,CHECKPOINT_SHA


def score(cfg,folder):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    root=Path(cfg['output']);target=root/folder
    cohort=validate_cohort(read(root/'cohort.json'));rows=read(target/'captions.json')
    check_rows(rows,cohort['valid_ids']);receipt=read(target/'worker.json')
    if (not receipt['complete'] or receipt['source_checkpoint_sha256']!=CHECKPOINT_SHA
            or receipt['cohort_sha256']!=cohort['sha256'] or receipt['captions_sha256']!=sha(target/'captions.json')):
        raise ValueError('Changed/incomplete decode output')
    rows=sorted(rows,key=lambda r:r['coco_id'])
    full=read(cfg['cached_reference_ptb'])
    gts={str(i):full[str(i)] for i in sorted(cohort['valid_ids'])}
    hyp=PTBTokenizer().tokenize({str(r['coco_id']):[dict(caption=r['caption'])] for r in rows})
    save(target/'reference_ptb.json',gts);save(target/'caption_ptb.json',hyp)
    b,_=Bleu(4).compute_score(gts,hyp);c,per=Cider().compute_score(gts,hyp);r,_=Rouge().compute_score(gts,hyp)
    save(target/'cider_per_image.json',[dict(coco_id=int(i),CIDEr=float(v)) for i,v in zip(gts,per)])
    source=target/'chair_input.json';result=target/'chair_output.json';chair=Path(cfg['chair'])
    save(source,[dict(image_id=r['coco_id'],caption=r['caption']) for r in rows])
    subprocess.run([sys.executable,'-u',str(chair/'chair.py'),'--cap_file',str(source),
                    '--cache',str(chair/'chair.pkl'),'--save_path',str(result)],cwd=chair,check=True,timeout=600)
    point,counts=chair_counts(read(result),rows)
    metrics=dict(BLEU_1=float(b[0]),BLEU_4=float(b[3]),CIDEr=float(c),ROUGE_L=float(r),
                 **point,NLL=receipt['NLL'],mean_words=receipt['mean_words'])
    if not all(np.isfinite(v) for v in metrics.values()):raise ValueError('Nonfinite metrics')
    save(target/'metrics.json',dict(metrics=metrics,counts=counts,images=len(rows),
         captions_sha256=sha(target/'captions.json'),cohort_sha256=cohort['sha256'],
         metric_scope='VALID1000 subset IDF, not directly comparable with published VALID/TEST5000 CIDEr',
         CHAIR_scope='COCO object categories only; does not verify action/attribute/relation truth'))
    return metrics


def comparison(cfg):
    root=Path(cfg['output']);cohort=validate_cohort(read(root/'cohort.json'))
    results={}
    for arm in ('control','null'):
        end=read(root/arm/'complete.json')
        if not end['complete'] or end['updates']!=500 or end['cohort_sha256']!=cohort['sha256']:
            raise ValueError('Refuse comparison of partial arms')
        results[arm]={label:read(root/arm/label/'metrics.json')['metrics'] for label in ('before','after')}
    delta={label:{k:results['null'][label][k]-results['control'][label][k] for k in results['null'][label]}
           for label in ('before','after')}
    difference_in_differences={k:delta['after'][k]-delta['before'][k] for k in delta['after']}
    a,b=results['control']['after'],results['null']['after']
    usage=read(root/'null/after/null_usage.json')
    available=[v['active'] for v in usage.values() if v.get('active',{}).get('count',0)]
    collapse=not available or any(s['above_point9']/s['count']>=.9 for s in available)
    gates=dict(CIDEr_drop_at_most_half_point=b['CIDEr']>=a['CIDEr']-.005,
               CHAIRs_lower_at_least_half_percentage_point=b['CHAIRs']<=a['CHAIRs']-.005+1e-12,
               Recall_drop_at_most_one_percentage_point=b['Recall']>=a['Recall']-.01,
               caption_length_at_least_95percent=b['mean_words']>=a['mean_words']*.95,
               no_near_total_null_collapse=not collapse)
    per=[]
    c1={r['coco_id']:r['CIDEr'] for r in read(root/'control/after/cider_per_image.json')}
    c2={r['coco_id']:r['CIDEr'] for r in read(root/'null/after/cider_per_image.json')}
    h1={r['image_id']:r for r in read(root/'control/after/chair_output.json')['sentences']}
    h2={r['image_id']:r for r in read(root/'null/after/chair_output.json')['sentences']}
    for i in sorted(cohort['valid_ids']):
        per.append([c2[i]-c1[i],float(bool(h2[i]['mscoco_hallucinated_words']))-float(bool(h1[i]['mscoco_hallucinated_words']))])
    values=np.array(per);rng=np.random.default_rng(20261129);samples=[]
    for _ in range(40):samples.append(values[rng.integers(0,len(values),(250,len(values)))].mean(1))
    interval=np.quantile(np.concatenate(samples),[.025,.975],axis=0).T.tolist()
    save(root/'comparison.json',dict(status='M3_NULL_PROMPT_PILOT_COMPLETE',results=results,
         candidate_minus_control=delta,difference_in_differences=difference_in_differences,
         endpoint_paired_CI95=dict(CIDEr=interval[0],CHAIRs=interval[1]),
         gates=gates,numerical_continue_gate=all(gates.values()),null_usage=usage,
         decision='Candidate requires paired-example review before any scale-up; no automatic full run.',
         scope='One-seed M3-only CE adaptation from SCST2, reused VALID1000. No TEST/rerank or claim of new SOTA. Fixed subset IDF.'))
    print('PILOT:',results,'gates:',gates,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('folder',nargs='?');args=p.parse_args()
    cfg=read(args.config)
    if args.folder:score(cfg,args.folder)
    else:comparison(cfg)
