"""Count saved CHAIR annotations only; no model, tokenizer or scorer execution."""
import csv,hashlib,json,math,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;E=P.parent
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def counts(r):
    g=r['mscoco_generated_words'];h=r['mscoco_hallucinated_words'];gt=set(r['mscoco_gt_words']);u=set(g)
    if len(h)>len(g):raise ValueError('Invalid CHAIR denominator')
    return dict(mentions=len(g),unique=len(u),true_mentions=len(g)-len(h),true_unique=len(u&gt),gt=len(gt),hallucinated_mentions=len(h),flag=int(bool(h)),words=len(r['caption'].split()))
def aggregate(rows):
    n=len(rows);tot={k:sum(r[k] for r in rows) for k in rows[0]}
    evaluable=[r for r in rows if r['gt']>0]
    return dict(images=n,counts=tot,mentions_per_caption=tot['mentions']/n,unique_classes_per_caption=tot['unique']/n,true_mentions_per_caption=tot['true_mentions']/n,true_unique_classes_per_caption=tot['true_unique']/n,recall_micro_percent=100*tot['true_unique']/tot['gt'],recall_macro_percent=100*sum(r['true_unique']/r['gt'] for r in evaluable)/len(evaluable),recall_macro_images=len(evaluable),CHAIRs_percent=100*tot['flag']/n,CHAIRi_percent=100*tot['hallucinated_mentions']/tot['mentions'],mean_words_whitespace=tot['words']/n,zero_object_caption_percent=100*sum(r['mentions']==0 for r in rows)/n)
def main():
    checks=[];sources={};arms={};truth=None;ids=None
    def check(name,ok):
        if not ok:raise AssertionError(name)
        checks.append(name)
    def add(key,path,expected,provenance):
        nonlocal truth,ids
        raw=read(path)['sentences'];indexed={r['image_id']:r for r in raw}
        check(key+' unique5000',len(raw)==len(indexed)==5000)
        current={i:sorted(set(r['mscoco_gt_words'])) for i,r in indexed.items()}
        if truth is None:truth=current;ids=sorted(indexed)
        check(key+' same IDs and GT',truth==current)
        arms[key]={i:counts(indexed[i]) for i in ids}
        point=aggregate(list(arms[key].values()))
        check(key+' CHAIR historical',math.isclose(point['CHAIRs_percent']/100,expected['CHAIRs'],abs_tol=1e-12) and math.isclose(point['CHAIRi_percent']/100,expected['CHAIRi'],abs_tol=1e-12))
        sources[key]=dict(path=str(path.relative_to(E)),sha256=sha(path),provenance=provenance)
    manifest=read(E/'detector_overlap_subsets/INPUT_MANIFEST.json')
    for key,folder in [('baseline_ce42','matched_visual_baseline/test_review_cache'),('m2_ce42','bank_only_ablation/test_v245_review_cache'),('full_ce42','test_ablation_bootstrap/full_review_cache')]:
        base=E/folder;seal=read(base/'ARCHIVE_MANIFEST.json')['files'];path=base/'chair_output.json'
        expected_sha=seal['chair_output.json']
        check(key+' seal',sha(path)==expected_sha)
        sourcekey='full_ce42_d' if key=='full_ce42' else key
        prov=manifest['sources'][sourcekey]
        add(key,path,prov['full_TEST_metrics'],prov)
    base=E/'rerank_component_ablation/seven_review_cache';seal=read(base/'ZIP_INVENTORY.json')
    seals={x['name']:x['sha256'] for x in seal['files']};old=read(E/'rerank_component_ablation/RESULT_SEVEN_V226.json')
    for stage in ('CE43','SCST2_43'):
        for policy in ('D','O','DO','DCO'):
            rel=f'{stage}/{policy}_chair.json';path=base/rel
            check(rel+' seal',sha(path)==seals[rel])
            caps=read(base/stage/(policy+'_captions.json'));cap={r['image_id']:r['caption'] for r in caps}
            check(rel+' caption link',len(caps)==len(cap)==5000 and all(cap[r['image_id']]==r['caption'] for r in read(path)['sentences']))
            add(stage+'_'+policy,path,old['metrics'][stage][policy],dict(checkpoint=old['checkpoints'][stage],output_version=226,weights_D_C_O=old['weights'][policy]))
    overlap=read(E/'detector_training_overlap/RESULT.json')['intersection_ids']
    groups=dict(TEST5000=ids,val2017=overlap['val2017'],train2017=overlap['train2017'])
    check('partition',len(groups['val2017'])==593 and len(groups['train2017'])==4407 and set(groups['val2017']).isdisjoint(groups['train2017']) and set(groups['val2017'])|set(groups['train2017'])==set(ids))
    result={group:{a:aggregate([rows[i] for i in sub]) for a,rows in arms.items()} for group,sub in groups.items()}
    paired={}
    for stage in ('CE43','SCST2_43'):
        paired[stage]={}
        for other in ('D','DCO'):
            o=arms[stage+'_O'];x=arms[stage+'_'+other];m=result['TEST5000']
            item={k:m[stage+'_O'][k]-m[stage+'_'+other][k] for k in m[stage+'_O'] if k not in ('counts','images')}
            item['images_with_fewer_same_more_mentions']=[sum((o[i]['mentions']<x[i]['mentions'],o[i]['mentions']==x[i]['mentions'],o[i]['mentions']>x[i]['mentions'])[j] for i in ids) for j in range(3)]
            paired[stage]['O_minus_'+other]=item
    # Small hand-computed fixture distinguishes repeated mentions, classes and macro/micro recall.
    fixture=counts(dict(mscoco_generated_words=['person','person','dog'],mscoco_hallucinated_words=[['dog','dog']],mscoco_gt_words=['person','cat'],caption='two people and a dog'))
    check('repetition fixture',fixture['mentions']==3 and fixture['unique']==2 and fixture['true_unique']==1 and fixture['true_mentions']==2)
    z=dict(mentions=0,unique=0,true_mentions=0,true_unique=0,gt=1,hallucinated_mentions=0,flag=0,words=1)
    f=aggregate([fixture,z]);check('recall fixture',math.isclose(f['recall_micro_percent'],100/3) and f['recall_macro_percent']==25 and f['zero_object_caption_percent']==50)
    for group,sub in groups.items():
        for arm in arms:
            check(group+' '+arm+' finite',all(math.isfinite(v) for v in result[group][arm].values() if isinstance(v,(int,float))))
    output=dict(status='OBJECT_COVERAGE_COMPLETE',date='2026-12-08',protocol_sha256=sha(P/'PROTOCOL.md'),metrics=result,paired=paired,sources=sources,checks=checks,checks_passed=len(checks),models_or_scorers_run=False,recall_definition='micro: sum unique generated classes intersect CHAIR GT / sum GT classes; macro: mean per-image same ratio excluding images with empty CHAIR GT (4966 evaluable images)',limitations=['COCO class mentions, not number of physical instances','CHAIR lexicon/ambiguity and incomplete annotation limits apply','CE42 architecture comparison separate from CE43/SCST43 reranker comparison','YOLO overlap4407/train and593/detector-val remains; no causal or significance claim'])
    (P/'RESULT.json').write_text(json.dumps(output,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    with (P/'METRICS.csv').open('w',encoding='utf-8-sig',newline='') as f:
        keys=[k for k in next(iter(result['TEST5000'].values())) if k!='counts'];w=csv.DictWriter(f,fieldnames=['group','arm']+keys);w.writeheader()
        for group,values in result.items():
            for arm,v in values.items():w.writerow(dict(group=group,arm=arm,**{k:v[k] for k in keys}))
    print(json.dumps(dict(checks=len(checks),metrics=result['TEST5000'],paired=paired),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
