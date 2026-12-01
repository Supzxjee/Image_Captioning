"""Format already-audited results for the manuscript; no scorer/model execution."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SOURCES={
 'baseline':'experiments/matched_visual_baseline/TEST_RESULT.json',
 'm2':'experiments/bank_only_ablation/TEST_RESULT.json',
 'zero':'experiments/prompt_text_ablation/TEST_RESULT.json',
 'full42':'experiments/clip_patch_baseline/CSA_PER_CAPTION_BEST9_TEST5000_RESULT.json',
 'full43':'experiments/beam_scst_epoch2/RUN1_RESULT.json',
 'baseline_scst':'experiments/baseline_beam_scst/RUN1_RESULT.json',
 'seed_ce':'experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_TEST_RESULT.json',
 'seed_rerank':'experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_RERANK_TEST_RESULT.json',
 'bootstrap':'experiments/test_ablation_bootstrap/RESULT.json'}
METRICS=[('BLEU-1','BLEU_1'),('BLEU-4','BLEU_4'),('METEOR','METEOR'),('ROUGE-L','ROUGE_L'),
         ('CIDEr','CIDEr'),('SPICE','SPICE'),(r'CHAIRs (\%)','CHAIRs'),(r'CHAIRi (\%)','CHAIRi')]


def read(name):return json.loads((ROOT/SOURCES[name]).read_text(encoding='utf-8'))
def fmt(v,digits=2):return f'{v:.{digits}f}'.replace('.',',')


def table(name,title,label,headers,values):
    rows=[r'\begin{table}[H]',r'\centering\small',r'\caption{'+title+'}',r'\label{'+label+'}',
          r'\setlength{\tabcolsep}{9pt}',r'\begin{tabular}{l'+'r'*len(values)+'}',r'\toprule',
          'Thang đo & '+' & '.join(headers)+r' \\',r'\midrule']
    for display,key in METRICS:
        points=[m[key]*100 for m in values]
        best=min(points) if key.startswith('CHAIR') else max(points)
        cells=[r'\textbf{'+fmt(v)+'}' if abs(v-best)<1e-8 else fmt(v) for v in points]
        rows.append(display+' & '+' & '.join(cells)+r' \\')
    rows.extend([r'\bottomrule',r'\end{tabular}',r'\end{table}'])
    (HERE/name).write_text('\n'.join(rows)+'\n',encoding='utf-8')


def build():
    data={k:read(k) for k in SOURCES}
    baseline=data['baseline_scst']['TEST']['metrics']
    full=data['full43']['TEST']['metrics']
    assert data['baseline_scst']['training']['updates']==7082 and data['full43']['training']['updates']==7082
    table('table_scst.tex','Kết quả sau hai epoch SCST trên TEST5000.','tab:scst',
          ['Baseline','Đầy đủ','Đầy đủ + rerank'],[baseline,full['decoder_rank0'],full['clip_object_fixed']])
    table('table_ablation.tex','Ablation sau CE, cùng seed 42, chưa SCST và chưa rerank.','tab:ablation',
          ['Baseline','M2','M2 + M3, chữ 0','M2 + M3'],[data[k]['metrics'] for k in ('baseline','m2','zero','full42')])
    ce=data['seed_ce']['statistics'];rr=data['seed_rerank']['statistics']['clip_object_fixed']
    rows=[r'\begin{table}[H]\centering\small',r'\caption{Độ biến thiên qua ba seed của mô hình đầy đủ sau CE.}',
          r'\label{tab:seeds}',r'\begin{tabular}{lrr}\toprule',r'Thang đo & Chưa rerank & Có rerank \\\midrule']
    for display,key in METRICS:
        rows.append(display+' & '+fmt(ce[key]['mean'])+r' $\pm$ '+fmt(ce[key]['sample_std'])+' & '+
                    fmt(rr[key]['mean'])+r' $\pm$ '+fmt(rr[key]['sample_std'])+r' \\')
    rows.extend([r'\bottomrule\end{tabular}',r'\end{table}'])
    (HERE/'table_seeds.tex').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    rows=[r'\begin{table}[H]\centering\small',r'\caption{Độ bất định của ablation CE bằng paired bootstrap.}',
          r'\label{tab:bootstrap}',r'\begin{tabular}{llrrr}\toprule',
          r'So sánh & Thang đo & Chênh lệch & Khoảng 95\% & Khoảng 99,17\% \\\midrule']
    for group,display in (('full_minus_zero','Full $-$ chữ 0'),('full_minus_m2','Full $-$ M2')):
        for key,metric in (('CIDEr_x100','CIDEr'),('CHAIRs_pp','CHAIRs'),('CHAIRi_pp','CHAIRi')):
            r=data['bootstrap']['comparisons'][group]['metrics'][key]
            ci=lambda k:'['+'; '.join(fmt(v,3) for v in r[k])+']'
            rows.append(display+' & '+metric+' & '+fmt(r['difference'],3)+' & '+ci('ci95_pointwise')+' & '+ci('ci_bonferroni_six')+r' \\')
    rows.extend([r'\bottomrule\end{tabular}',r'\end{table}'])
    (HERE/'table_bootstrap.tex').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    quality=json.loads((ROOT/'tmp/method_docx_20261127/qualitative/candidate_manifest.json').read_text(encoding='utf-8'))
    selected=[]
    for r in quality['candidates']:
        if r['coco_id'] in (39430,7288,39516,127556):
            path=HERE/f"figures/coco_{r['coco_id']}.jpg"
            assert hashlib.sha256(path.read_bytes()).hexdigest()==r['expected_jpeg_sha256']
            selected.append(r)
    manifest=dict(date='2026-12-01',sources={k:dict(path=p,sha256=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()) for k,p in SOURCES.items()},
        qualitative_cases=selected,models_or_scorers_executed=False,
        baseline_seed=42,full_SCST_seed=43,matched_seed_SCST=False)
    (HERE/'EVIDENCE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('4 LaTeX tables + evidence manifest from 9 audited results; no models/scorers')


if __name__=='__main__':build()
