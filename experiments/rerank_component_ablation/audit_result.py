"""Audit cached user output with stdlib counts/hashes only; never run metric scorers."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys

HERE=Path(__file__).resolve().parent
CACHE=HERE/'run_v2_review_cache'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(name,p):
    spec=importlib.util.spec_from_file_location(name,p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module

def main():
    inventory=read(CACHE/'ZIP_INVENTORY.json');build=read(HERE/'BUILD_MANIFEST_V2.json')
    for r in inventory['files']:
        if 'sha256' in r:assert sha(CACHE/r['name'])==r['sha256'],r['name']
    receipt=read(CACHE/'source_receipt.json');snapshot=read(CACHE/'input_snapshot.json');result=read(CACHE/'result.json')
    assert receipt['source_sha256']==build['source_sha256']
    for name,h in receipt['source_sha256'].items():assert sha(CACHE/'source'/name)==h,name
    for k in ('snapshot_sha256','compressed_sha256','snapshot_url'):assert receipt[k]==build[k],k
    assert sha(CACHE/'input_snapshot.json')==build['snapshot_sha256']
    assert read(CACHE/'run_status.json')==dict(complete=True,training=False,caption_inference=False,CLIP_inference=False,test_tuning=False)
    assert result['status']=='SCST2_RERANK_COMPONENT_ABLATION_COMPLETE' and result['images']==5000
    assert result['checkpoint_sha256']==snapshot['checkpoint_sha256']==build['checkpoint_sha256']
    assert result['source_version']==snapshot['source_version']=='ducanh3/notebook7bc83c4c76/202'
    assert result['seed']==43 and result['SCST_epochs']==2
    env=read(CACHE/'environment.json');evaluator=read(CACHE/'evaluator_replay_receipt.json');old=snapshot['historical_environment']
    assert evaluator['passed'] and evaluator['expected_files']==old['evaluator_files']
    for k,v in old['evaluator_files'].items():assert env['evaluator_files'][k]==v,k
    for k in ('pycocoevalcap','java_archive_sha256','corenlp_archive_sha256','corenlp_version'):assert env[k]==old[k],k
    assert sha(CACHE/'assets/chair/chair.py')==evaluator['chair_sha256']['chair.py']
    assert read(CACHE/'smoke.json')['passed']
    selection=read(CACHE/'selection_receipt.json');tokenization=read(CACHE/'tokenization_receipt.json')
    assert result['input_receipt']==selection and selection['snapshot_sha256']==build['snapshot_sha256']
    assert selection['images']==5000 and selection['candidates']==25000 and tokenization['selection']==selection
    for seal in (selection,tokenization):
        for name,h in seal['files_sha256'].items():assert sha(CACHE/name)==h,name
    rows={r['coco_id']:r for r in snapshot['rows']};ids=set(rows)
    assert len(ids)==len(snapshot['rows'])==5000 and sum(len(r['candidates']) for r in rows.values())==25000
    refs=read(CACHE/'references.json');assert refs==snapshot['references']
    assert len(refs)==5000 and {r['coco_id'] for r in refs}==ids
    for name in tokenization['files_sha256']:
        tokens=read(CACHE/name);assert len(tokens)==5000 and {int(i) for i in tokens}==ids
    sys.path.insert(0,str(CACHE/'source'))
    from ablation_data import select,METRICS,POLICIES
    counter=load('audit_counts_only',CACHE/'source/saved_quality_data.py')
    points=result['metrics'];captions={};chair={};counts={};perimage={};rank_hist={};length={}
    for p in POLICIES:
        caps=read(CACHE/(p+'_captions.json'));assert len(caps)==5000
        captions[p]={r['coco_id']:r for r in caps};assert set(captions[p])==ids
        for i,r in rows.items():
            item=captions[p][i];rank=item['selected_rank']
            assert type(rank)==int and 0<=rank<5 and item['caption']==r['candidates'][rank]['caption']
            if p=='DC':assert (rank,item['caption'])==select(r,'DC')
            else:assert rank==(0 if p=='D' else r['expected_DCO_rank']) and item['caption']==r['expected_'+p]
        phases={}
        for mode in ('basic','chair')+(('meteor','spice') if p=='DC' else ()):
            phase=read(CACHE/(p+'_'+mode+'.json'))
            assert phase['images']==5000 and phase['input_sha256']==tokenization['files_sha256']
            phases.update(phase['metrics'])
        if p!='DC':
            for k in ('METEOR','SPICE'):phases[k]=snapshot['historical_metrics'][p][k]
            assert all(abs(v-snapshot['historical_metrics'][p][k])<1e-7 for k,v in phases.items())
        assert set(phases)==set(METRICS)==set(points[p])
        for k,v in phases.items():
            assert math.isfinite(v) and v==points[p][k] and abs(result['display_x100'][p][k]-v*100)<1e-10
        c=read(CACHE/(p+'_cider_per_image.json'));assert len(c)==5000 and {r['coco_id'] for r in c}==ids
        assert all(math.isfinite(r['CIDEr']) for r in c) and abs(statistics.fmean(r['CIDEr'] for r in c)-points[p]['CIDEr'])<1e-12
        perimage[p]={r['coco_id']:r['CIDEr'] for r in c}
        raw_chair=read(CACHE/(p+'_chair_output.json'));m,n=counter.chair_counts(raw_chair,caps)
        assert n==read(CACHE/(p+'_chair_counts.json')) and n['images']==5000
        assert all(abs(m[k]-points[p][k])<1e-12 for k in ('CHAIRs','CHAIRi'))
        chair[p]={r['image_id']:r for r in raw_chair['sentences']};counts[p]=n
        rank_hist[p]={str(r):sum(c['selected_rank']==r for c in caps) for r in range(5)}
        length[p]=statistics.fmean(len(r['caption'].split()) for r in caps)
    with (CACHE/'metrics_x100.csv').open(encoding='utf-8-sig',newline='') as f:
        csv_rows=list(csv.DictReader(f))
    assert len(csv_rows)==3
    for r in csv_rows:
        for k in METRICS:assert abs(float(r[k])-points[r['policy']][k]*100)<1e-10
    changes={}
    for a,b in [('D','DC'),('DC','DCO'),('D','DCO')]:
        fixed=sum(bool(chair[a][i]['metrics']['CHAIRs']) and not chair[b][i]['metrics']['CHAIRs'] for i in ids)
        regressed=sum(not chair[a][i]['metrics']['CHAIRs'] and bool(chair[b][i]['metrics']['CHAIRs']) for i in ids)
        assert fixed-regressed==counts[a]['hallucinated_captions']-counts[b]['hallucinated_captions']
        changes[b+'-minus-'+a]=dict(delta_x100={k:(points[b][k]-points[a][k])*100 for k in METRICS},caption_changes=sum(captions[a][i]['caption']!=captions[b][i]['caption'] for i in ids),rank_changes=sum(captions[a][i]['selected_rank']!=captions[b][i]['selected_rank'] for i in ids),hallucination_corrected=fixed,hallucination_regressed=regressed,CHAIRs_relative_reduction=(points[a]['CHAIRs']-points[b]['CHAIRs'])/points[a]['CHAIRs']*100)
    assert 'torch' not in sys.modules and 'pycocoevalcap' not in sys.modules
    report=dict(status='RERANK_COMPONENT_ABLATION_COMPLETE_AUDITED',date='2026-12-04',output_version='ducanh3/notebook7bc83c4c76/223',owner_context='ducanh3/notebook7bc83c4c76 carried forward; user confirmed version223',checkpoint_source=result['source_version'],checkpoint_sha256=result['checkpoint_sha256'],ZIP_sha256=inventory['zip_sha256'],cached_text_files=len(inventory['files']),source_SHA_files=len(receipt['source_sha256']),images=5000,candidates=25000,seed=43,SCST_epochs=2,metrics=points,display_x100=result['display_x100'],counts=counts,mean_words=length,rank_histogram=rank_hist,comparisons=changes,verification=['All cached text/source/input snapshot/caption/tokenization seals match','5000 IDs ×5 candidates; exact historical D/DCO caption/rank and DC selection replay','Evaluator asset metadata matches original source202; smoke and metric phases complete','All8 metrics and CSV consistent; CIDEr per-image means and CHAIR counts independently aggregated','No model/CLIP/detector inference or TEST tuning in user-run receipt'],provenance=result['provenance'],limits=['One checkpoint seed43 and fixed candidate pool; no seed-variance or statistical-significance conclusion.','Retrospective historically exposed TEST; weights kept fixed, not tuned here.','Object-score is detector heuristic; CHAIR does not establish attribute/action/relation accuracy.','Historical D/DCO METEOR/SPICE reused; DC values newly scored. No independent local METEOR/SPICE execution.','CHAIR/D/CIDEr values audited from supplied text; binaries/JAR/cache not re-executed or loaded locally.'],local_models_executed=False,local_scorers_executed=False,local_Java_executed=False)
    (HERE/'RESULT_V223.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=report['status'],counts=counts,comparisons=changes,mean_words=length),ensure_ascii=False,indent=2))

if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf-8');main()
