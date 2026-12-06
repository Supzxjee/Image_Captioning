"""USER-RUN CPU scorers; no Torch imports or model inference. TRAIN only."""
import argparse
from collections import Counter,defaultdict
import gzip
import hashlib
import inspect
import json
import math
from pathlib import Path
import pickle
import sys
import textwrap
import time
from audit_common import (N,WEIGHT_SHA,RULE,SEED,digest,read,save,sha,jsonl,pair_options,
                          validate_beams,descriptive,wilson)


def load_chair(path):
    path=Path(path).resolve()
    sys.path.insert(0,str(path.parent))
    import chair
    if Path(chair.__file__).resolve()!=path.with_name('chair.py'):
        raise ValueError('Wrong CHAIR module; use the sealed cache source')
    class Reader(pickle.Unpickler):
        def find_class(self,module,name):
            if name == 'CHAIR' and module in ('chair','__main__'): return chair.CHAIR
            return super().find_class(module,name)
    # Only load cache whose member SHA was checked against the sealed original receipt.
    with path.open('rb') as stream:return Reader(stream).load()


def fixed_compute(scorer, documents):
    """Keep upstream CIDEr formula; freeze only its reference document count."""
    from pycocoevalcap.cider import cider_scorer as module
    original = textwrap.dedent(inspect.getsource(module.CiderScorer.compute_cider))
    before = 'self.ref_len = np.log(float(len(self.crefs)))'
    if original.count(before) != 1: raise ValueError('Unreviewed pycocoevalcap source; do not silently change scorer')
    modified = original.replace(before,'self.ref_len = np.log(float(self.training_documents))')
    namespace = dict(module.__dict__); exec(compile(modified,'<fixed TRAIN document count>','exec'),namespace)
    scorer.training_documents = documents
    values = namespace['compute_cider'](scorer)
    return values,dict(upstream_source_sha256=hashlib.sha256(original.encode()).hexdigest(),
        adapted_source_sha256=hashlib.sha256(modified.encode()).hexdigest(),
        exactly_one_replacement=True,upstream_expression=before,training_documents=documents,
        n=4,sigma=6.,implementation='pycocoevalcap==1.2 CiderScorer; only document count frozen')


def runtime_scorer_check():
    import numpy as np
    from importlib.metadata import version
    from pycocoevalcap.cider.cider_scorer import CiderScorer,cook_refs
    from pycocoevalcap.cider.cider import Cider
    if version('pycocoevalcap')!='1.2' or version('nltk')!='3.9.2':raise ValueError('Changed scorer/tokenizer versions')
    refs={str(i):[t] for i,t in enumerate(['a dog on the grass','a cat near the bed','a bicycle by a man','two cups on the table'])}
    hyp={i:[r[0]] for i,r in refs.items()}; _,gold=Cider().compute_score(refs,hyp)
    scorer=CiderScorer()
    for i in refs: scorer+=(hyp[i][0],refs[i])
    scorer.compute_doc_freq(); original_crefs=scorer.crefs[:]; original_ctest=scorer.ctest[:]
    all_,receipt=fixed_compute(scorer,4); np.testing.assert_allclose(all_,gold,rtol=0,atol=1e-12)
    scorer.crefs=original_crefs[:2];scorer.ctest=original_ctest[:2]
    subset,_=fixed_compute(scorer,4);np.testing.assert_allclose(subset,gold[:2],rtol=0,atol=1e-12)
    return dict(passed=True,standard_full_equals_adapted=True,subset_keeps_full_IDF_scores=True,**receipt)


def prepare_labels(cfg):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.cider.cider_scorer import precook
    from coco_annotations import annotations_for
    out=Path(cfg['output']); cohort=read(out/'cohort.json'); wanted=set(cohort['ids'])
    if digest({k:v for k,v in cohort.items() if k!='sha256'})!=cohort['sha256']: raise ValueError('Changed cohort')
    save(out/'scorer_runtime_check.json',runtime_scorer_check())
    print('CPU: tokenizing all113287 TRAIN reference documents once; no model.',flush=True)
    with gzip.open(out/'references_train_raw.json.gz','rt',encoding='utf-8') as f: raw=json.load(f)
    if len(raw)!=113287: raise ValueError('Wrong TRAIN reference corpus')
    ptb=PTBTokenizer().tokenize({i:[dict(caption=t) for t in refs] for i,refs in raw.items()})
    df=Counter()
    for i,refs in ptb.items():
        df.update(set(ng for ref in refs for ng in precook(ref)))
    with gzip.open(out/'train_document_frequency.jsonl.gz','wt',encoding='utf-8') as stream:
        for ngram,count in sorted(df.items()): stream.write(json.dumps([ngram,count])+'\n')
    save(out/'references_selected_ptb.json',{str(i):ptb[str(i)] for i in cohort['ids']})
    with gzip.open(out/'references_train_ptb.json.gz','wt',encoding='utf-8') as f:json.dump(ptb,f)
    del ptb,df
    images,annotations,categories,origin=annotations_for(wanted,cfg,time.monotonic()+cfg['cpu_seconds'])
    evaluator=load_chair(Path(cfg['chair'])/'chair.pkl'); names={r['id']:r['name'] for r in categories}
    verified={}; refs={str(r['image_id']):r['chair_references'] for r in cohort['records']}
    for i in cohort['ids']:
        instance={evaluator.inverse_synonym_dict.get(names[a['category_id']],names[a['category_id']]) for a in annotations[i]}
        reference={node for t in refs[str(i)] for node in evaluator.caption_to_words(t)[1]}
        union=instance|reference
        if i not in evaluator.imid_to_objects or set(evaluator.imid_to_objects[i])!=union:
            raise ValueError(f'Cached CHAIR differs from instance+all TRAIN references for image{i}')
        verified[str(i)]=dict(objects=sorted(union),instance_objects=sorted(instance),
             reference_objects=sorted(reference),instances=len(annotations[i]),official_image=images[i])
    save(out/'ground_truth_selected.json',verified)
    save(out/'label_source_receipt.json',dict(complete=True,images=N,instance_annotation_source=origin,
         chair_py_sha256=sha(Path(cfg['chair'])/'chair.py'),chair_pickle_sha256=sha(Path(cfg['chair'])/'chair.pkl'),
         union_reconstructed_and_cache_matched=True,YOLO_labels=False,TRAIN_only=True,
         df_sha256=sha(out/'train_document_frequency.jsonl.gz'),documents=113287,
         all_references_raw_sha256=sha(out/'references_train_raw.json.gz'),
         selected_ptb_sha256=sha(out/'references_selected_ptb.json'),
         ground_truth_sha256=sha(out/'ground_truth_selected.json'),cohort_sha256=cohort['sha256']))
    print('CPU labels ready: instance+all refs union verified for5000 TRAIN images.',flush=True)


def score(cfg):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.cider.cider_scorer import CiderScorer
    out=Path(cfg['output']);cohort=read(out/'cohort.json');source=read(out/'label_source_receipt.json')
    if (source['df_sha256']!=sha(out/'train_document_frequency.jsonl.gz')
            or source['selected_ptb_sha256']!=sha(out/'references_selected_ptb.json')
            or source['ground_truth_sha256']!=sha(out/'ground_truth_selected.json')
            or source['cohort_sha256']!=cohort['sha256']): raise ValueError('Changed CPU label inputs')
    rows=[];worker=[]
    for rank in (0,1):
        r=read(out/f'worker_rank{rank}.json');p=out/f'candidates_rank{rank}.jsonl';worker.append(r)
        if (not r['complete'] or r['images']!=2500 or r['checkpoint_sha256']!=WEIGHT_SHA
                or r['cohort_sha256']!=cohort['sha256'] or r['candidates_sha256']!=sha(p)
                or r['source_hashes']!=cfg['source_hashes']):raise ValueError('Incomplete/changed worker')
        rows.extend(jsonl(p))
    if worker[0]['model_tensor_sha256']!=worker[1]['model_tensor_sha256']:raise ValueError('GPU model mismatch')
    validate_beams(rows,cohort['ids']);lookup={r['image_id']:r for r in rows};rows=[lookup[i] for i in cohort['ids']]
    flat=[dict(image_id=r['image_id'],**c) for r in rows for c in r['candidates']]
    hypotheses=PTBTokenizer().tokenize({str(j):[dict(caption=r['caption'])] for j,r in enumerate(flat)})
    refs=read(out/'references_selected_ptb.json');scorer=CiderScorer()
    for j,r in enumerate(flat):scorer+=(hypotheses[str(j)][0],refs[str(r['image_id'])])
    with gzip.open(out/'train_document_frequency.jsonl.gz','rt',encoding='utf-8') as f:
        scorer.document_frequency=defaultdict(float,{tuple(k):v for k,v in map(json.loads,f)})
    values,adapter=fixed_compute(scorer,113287);save(out/'cider_adapter_receipt.json',adapter)
    gt=read(out/'ground_truth_selected.json');evaluator=load_chair(Path(cfg['chair'])/'chair.pkl')
    if len(values)!=25000:raise ValueError('Wrong number of candidate scores')
    for r,value in zip(flat,values,strict=True):
        if not math.isfinite(float(value)):raise ValueError('Nonfinite CIDEr')
        words,nodes,_,_=evaluator.caption_to_words(r['caption']);supported=set(gt[str(r['image_id'])]['objects'])
        flagged=[dict(word=w,object=n) for w,n in zip(words,nodes) if n not in supported]
        r.update(cider_raw=float(value),cider_x100=100*float(value),flagged=bool(flagged),
                 generated_objects=nodes,flagged_objects=flagged,supported_objects=sorted(set(nodes)&supported))
    with (out/'candidates_scored.jsonl').open('x',encoding='utf-8') as f:
        for r in flat:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
    byimage=defaultdict(list)
    for r in flat:byimage[r['image_id']].append(r)
    pairs=[];representatives=[];funnels=[]
    for meta in cohort['records']:
        i=meta['image_id'];found,funnel=pair_options(byimage[i]);pairs.extend(found)
        if found:representatives.append(found[0])
        funnels.append(dict(image_id=i,source_split=meta['source_split'],
            instance_bucket='0-2' if gt[str(i)]['instances']<=2 else '3-5' if gt[str(i)]['instances']<=5 else '6+',**funnel))
    with (out/'pairs_all.jsonl').open('x',encoding='utf-8') as f:
        for r in pairs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    save(out/'pairs_representative.json',representatives);save(out/'funnel_per_image.json',funnels)
    def group(items):
        ids={r['image_id'] for r in items}; candidates=[r for r in flat if r['image_id'] in ids]
        result={k:sum(bool(r[k]) for r in items) for k in ('distinct','mixed','cidermargin','length')}
        result.update(images=len(items),top1_CHAIRs=sum(r['flagged'] for r in candidates if r['beam_rank']==0)/len(items) if items else None,
                      pool5_flag_rate=sum(r['flagged'] for r in candidates)/len(candidates) if candidates else None)
        return result
    ci=wilson(len(representatives),N);lengths=[p['chosen_length']-p['rejected_length'] for p in representatives]
    stats=dict(status='AUTOMATIC_AUDIT_COMPLETE_MANUAL_PENDING',images=N,candidates=len(flat),
         top1_CHAIRs=sum(r['flagged'] for r in flat if r['beam_rank']==0)/N,
         pool5_flag_rate=sum(r['flagged'] for r in flat)/len(flat),
         top1_CIDEr_x100=sum(r['cider_x100'] for r in flat if r['beam_rank']==0)/N,
         top1_CIDEr_scope='Full TRAIN IDF diagnostic; not identical TEST cohort IDF',
         images_with_any_flag=sum(any(r['flagged'] for r in rs) for rs in byimage.values()),
         distinct_caption_counts=dict(Counter(r['unique'] for r in funnels)),
         empty_caption_candidates=sum(r['empty'] for r in funnels),
         duplicate_rate=sum(r['duplicates'] for r in funnels)/(N*5),funnel=group(funnels),
         all_valid_pairs=len(pairs),unique_pair_images=len(representatives),pair_image_rate=len(representatives)/N,
         pair_image_rate_CI95=ci,projected_full_TRAIN_images=dict(point=113287*len(representatives)/N,
              CI95=[113287*v for v in ci],interpretation='estimate, not guaranteed available count'),
         by_source_split={s:group([r for r in funnels if r['source_split']==s]) for s in ('train','restval')},
         by_instance_bucket={s:group([r for r in funnels if r['instance_bucket']==s]) for s in ('0-2','3-5','6+')},
         flagged_object_occurrences=dict(Counter(v['object'] for r in flat for v in r['flagged_objects'])),
         delta_CIDEr_x100=descriptive([p['delta_cider_x100'] for p in representatives]),
         signed_length_chosen_minus_rejected=descriptive(lengths),
         chosen_longer_fraction=sum(v>0 for v in lengths)/len(lengths) if lengths else None,
         relative_length_gap=descriptive([p['relative_length_gap'] for p in representatives]),
         chosen_supported_object_classes=descriptive([len(p['chosen_supported_objects']) for p in representatives]),
         chosen_zero_recognized_objects=sum(not p['chosen_supported_objects'] for p in representatives),
         chosen_zero_recognized_fraction=sum(not p['chosen_supported_objects'] for p in representatives)/len(representatives) if representatives else None,
         pool_zero_recognized_fraction=sum(not r['generated_objects'] for r in flat)/len(flat),
         numeric_size_gate=len(representatives)>=500,manual_gate=None,shortcut_review='PENDING',
         manual_labels_created=False,training_executed=False,VALID_TEST_evaluated=False,
         rules=RULE,cohort_sha256=cohort['sha256'],checkpoint_sha256=WEIGHT_SHA)
    save(out/'statistics.json',stats)
    (out/'DECISION.md').write_text('# Khảo sát tự động đã hoàn tất; chờ kiểm thủ công\n\n'
        +f"Ảnh có cặp: {len(representatives)}/5000; số cặp: {len(pairs)}. Gate quy mô >=500: {stats['numeric_size_gate']}.\n\n"
        +'Chưa có nhãn người chấm; chưa kết luận đi/dừng hay hiệu quả DPO/SimPO. Kiểm độ dài/câu chung chung trước quyết định.\n',encoding='utf-8')
    print('AUTOMATIC AUDIT:',stats['funnel'],'; manual review pending, no training.',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');p.add_argument('phase',choices=['prepare','score']);a=p.parse_args()
    (prepare_labels if a.phase=='prepare' else score)(read(a.config))
