"""Audit v225 text/metadata/counts only; never run any model or metric scorer."""
import csv
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import statistics
import sys
from ablation_data import select, validate, METRICS, CHECKPOINT, VERSION

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CACHE = HERE / 'run1_review_cache'


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = []
    def check(name, condition):
        if not condition: raise AssertionError(name)
        checks.append(name)

    inv, manifest = read(CACHE/'ZIP_INVENTORY.json'), read(HERE/'BUILD_MANIFEST.json')
    for item in inv['files']:
        check('cached SHA '+item['name'], sha(CACHE/item['name']) == item['sha256'])
    source_receipt = read(CACHE/'source_receipt.json')
    check('five embedded source hashes match author manifest', source_receipt['source_sha256'] == manifest['source_sha256'])
    for name, digest in source_receipt['source_sha256'].items():
        check('source seal '+name, sha(CACHE/'source'/name) == digest)
    for key in ('snapshot_sha256','compressed_sha256','snapshot_url'):
        check('snapshot transport '+key, source_receipt[key] == manifest[key])
    check('uncompressed snapshot seal', sha(CACHE/'input_snapshot.json') == manifest['snapshot_sha256'])
    snapshot, result = read(CACHE/'input_snapshot.json'), read(CACHE/'result.json')
    check('snapshot validates original CE identity and exact top1', validate(snapshot))
    check('complete run flags', read(CACHE/'run_status.json') == dict(complete=True,training=False,caption_inference=False,CLIP_inference=False,test_tuning=False))
    check('CE result source and stage', result['status']=='CE_DC_WITH_SCST_REUSE_COMPLETE' and result['images']==5000 and result['checkpoint_sha256']==CHECKPOINT and result['source_version']==VERSION and result['seed']==43 and result['SCST_epochs']==0)
    check('D/C weights and absence of detector use', result['weights']==dict(D=[1,0],DC=[3/7,4/7]) and result['detector_used_in_selector'] is False and result['detector_still_used_upstream_M3'] is True)
    old_scst = read(ROOT/'experiments/rerank_component_ablation/RESULT_V223.json')
    reused = result['SCST_reused']
    check('SCST explicitly carried forward unchanged', reused == snapshot['SCST_reused'] and reused['output_version']==old_scst['output_version']=='ducanh3/notebook7bc83c4c76/223')
    for policy in ('D','DC'):
        check('reused SCST metrics/counts '+policy, reused['metrics'][policy]==old_scst['metrics'][policy] and reused['counts'][policy]==old_scst['counts'][policy])
    check('SCST transitions unchanged', reused['comparison']==old_scst['comparisons']['DC-minus-D'])
    env, replay = read(CACHE/'environment.json'), read(CACHE/'evaluator_replay_receipt.json')
    expected = snapshot['historical_environment']
    check('evaluator replay passed', replay['passed'] and replay['expected_files']==expected['evaluator_files'])
    for name, digest in expected['evaluator_files'].items():
        check('evaluator metadata '+name, env['evaluator_files'].get(name)==digest)
    for key in ('pycocoevalcap','java_archive_sha256','corenlp_archive_sha256','corenlp_version'):
        check('environment '+key, env[key]==expected[key])
    check('pinned CHAIR source', sha(CACHE/'assets/chair/chair.py') == replay['chair_sha256']['chair.py'] == '98728cd2b7fb8b97420b5f3bf14789dcad1d7d980de9c089b82856217387770d')
    check('user-run evaluator smoke', read(CACHE/'smoke.json')['passed'] is True)
    selection, tokenization = read(CACHE/'selection_receipt.json'), read(CACHE/'tokenization_receipt.json')
    check('selection receipt used by result', selection==result['input_receipt'] and selection['snapshot_sha256']==manifest['snapshot_sha256'] and selection['images']==5000 and selection['candidates']==25000)
    check('reference identity unchanged', sha(CACHE/'references.json')=='311ff29fc3dab1dde650a01b141c2498fbc44a4d7f96f63059dfffe0bdd6e776' and read(CACHE/'references.json')==snapshot['references'])
    for receipt in (selection, tokenization):
        for name,digest in receipt['files_sha256'].items():check('selection/tokenization seal '+name,sha(CACHE/name)==digest)
    rows={r['coco_id']:r for r in snapshot['rows']};ids=set(rows)
    check('5000 unique images and 25000 candidates',len(rows)==len(snapshot['rows'])==5000 and sum(len(r['candidates']) for r in rows.values())==25000)
    for name in tokenization['files_sha256']:
        check('PTB cohort '+name,{int(i) for i in read(CACHE/name)}==ids)
    spec=importlib.util.spec_from_file_location('pure_saved_chair_counts',CACHE/'source/saved_quality_data.py')
    counter=importlib.util.module_from_spec(spec);spec.loader.exec_module(counter)
    caps,chair,counts,length={}, {}, {}, {}
    for policy in ('D','DC'):
        records=read(CACHE/(policy+'_captions.json'));caps[policy]={r['coco_id']:r for r in records}
        check('caption cohort '+policy,len(records)==len(caps[policy])==5000 and set(caps[policy])==ids)
        check('all caption/rank choices replay '+policy,all((caps[policy][i]['selected_rank'],caps[policy][i]['caption'])==select(row,policy) for i,row in rows.items()))
        phases={}
        for mode in ('basic','chair')+(('meteor','spice') if policy=='DC' else ()):
            phase=read(CACHE/(policy+'_'+mode+'.json'))
            check('complete phase '+policy+'/'+mode,phase['images']==5000 and phase['input_sha256']==tokenization['files_sha256'])
            phases.update(phase['metrics'])
        if policy=='D':
            for key in ('METEOR','SPICE'):phases[key]=snapshot['historical_metrics']['D'][key]
            check('CE D historical metrics exactly replay',all(abs(value-snapshot['historical_metrics']['D'][key])<1e-7 for key,value in phases.items()))
        check('all8 finite metrics '+policy,set(phases)==set(METRICS)==set(result['metrics'][policy]) and all(math.isfinite(value) and value==result['metrics'][policy][key] and abs(value*100-result['display_x100'][policy][key])<1e-10 for key,value in phases.items()))
        per=read(CACHE/(policy+'_cider_per_image.json'))
        check('per-image CIDEr mean '+policy,len(per)==5000 and {r['coco_id'] for r in per}==ids and all(math.isfinite(r['CIDEr']) for r in per) and abs(statistics.fmean(r['CIDEr'] for r in per)-phases['CIDEr'])<1e-12)
        raw=read(CACHE/(policy+'_chair_output.json'));metric,counts[policy]=counter.chair_counts(raw,records)
        chair[policy]={r['image_id']:r for r in raw['sentences']}
        check('CHAIR counts and points '+policy,counts[policy]==read(CACHE/(policy+'_chair_counts.json'))==result['CE_summary'][policy]['counts'] and all(abs(metric[k]-phases[k])<1e-12 for k in ('CHAIRs','CHAIRi')) and metric['Recall']==result['CE_summary'][policy]['Recall'])
        length[policy]=statistics.fmean(len(r['caption'].split()) for r in records)
        check('mean caption length '+policy,length[policy]==result['CE_summary'][policy]['mean_words'])
    fixes=sum(bool(chair['D'][i]['mscoco_hallucinated_words']) and not chair['DC'][i]['mscoco_hallucinated_words'] for i in ids)
    new=sum(not chair['D'][i]['mscoco_hallucinated_words'] and bool(chair['DC'][i]['mscoco_hallucinated_words']) for i in ids)
    check('paired hallucination transitions',fixes==result['CE_DC_minus_D']['CHAIR_repairs'] and new==result['CE_DC_minus_D']['CHAIR_new_flags'] and new-fixes==counts['DC']['hallucinated_captions']-counts['D']['hallucinated_captions'])
    for key in METRICS:check('delta '+key,abs(result['CE_DC_minus_D']['delta_x100'][key]-100*(result['metrics']['DC'][key]-result['metrics']['D'][key]))<1e-10)
    for name,expected_rows in [('metrics_x100.csv',[('CE',p,result['metrics'][p]) for p in ('D','DC')]),('comparison_ce_scst_x100.csv',[('CE',p,result['metrics'][p]) for p in ('D','DC')]+[('SCST2_reused_v223',p,reused['metrics'][p]) for p in ('D','DC')])]:
        with (CACHE/name).open(encoding='utf-8-sig',newline='') as stream:table=list(csv.DictReader(stream))
        check('CSV rows '+name,len(table)==len(expected_rows))
        for row,(stage,policy,metric) in zip(table,expected_rows):check('CSV values '+name+'/'+stage+'/'+policy,row['policy']==policy and row.get('stage',stage)==stage and all(abs(float(row[k])-metric[k]*100)<1e-10 for k in METRICS))
    ce_dco=read(ROOT/'experiments/clip_patch_baseline/CSA_PER_CAPTION_SEED43_RERANK_TEST5000_RESULT.json')
    check('historical CE DCO context same checkpoint',ce_dco['result']['checkpoint_sha256']==CHECKPOINT and ce_dco['rerank_output_source']=='ducanh3/notebook7bc83c4c76/183')
    check('no forbidden local imports','torch' not in sys.modules and 'pycocoevalcap' not in sys.modules)
    audit=dict(status='CE_DC_COMPLETE_AUDITED_SCST_REUSED',date='2026-12-07',output_version='ducanh3/notebook7bc83c4c76/225',
               user_confirmed_version=225,owner_slug_carried_from_question_context=True,checkpoint_source=VERSION,checkpoint_sha256=CHECKPOINT,
               candidate_source='ducanh3/notebook7bc83c4c76/183',zip_sha256=inv['zip_sha256'],cached_text_files=len(inv['files']),
               source_files=len(source_receipt['source_sha256']),checks_passed=len(checks),checks=checks,
               CE_metrics=result['metrics'],CE_display_x100=result['display_x100'],CE_counts=counts,CE_mean_words=length,
               CE_comparison=dict(result['CE_DC_minus_D'],caption_changes=sum(caps['D'][i]['caption']!=caps['DC'][i]['caption'] for i in ids),rank_changes=sum(caps['D'][i]['selected_rank']!=caps['DC'][i]['selected_rank'] for i in ids)),
               SCST_reused=reused,context_CE_DCO=dict(source=ce_dco['rerank_output_source'],metrics=ce_dco['result']['metrics']['clip_object_fixed']),
               hypothesis='DC reduces CHAIR versus D within each fixed checkpoint',hypothesis_uniformly_supported=False,
               finding='CE DC improves CIDEr but worsens CHAIR; SCST DC reduces CHAIR with almost unchanged CIDEr. Not a stage-independent hallucination reduction.',
               provenance=result['provenance'],models_run_locally=False,scorers_run_locally=False,Java_run_locally=False,
               limitations=['One seed43 lineage; separate candidate pools across CE/SCST.','Retrospective TEST, fixed weights, no statistical significance assessed.',
                            'No detector in D/DC selection, but M3 still uses detector regions upstream.','CE D METEOR/SPICE and SCST metrics reused with explicit provenance.',
                            'Evaluator binaries were not re-executed or loaded locally; audit covers recorded outputs/source hashes/counts.'])
    (HERE/'RESULT_V225.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status=audit['status'],checks=len(checks),CE=result['display_x100'],transitions=audit['CE_comparison'],length=length),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
