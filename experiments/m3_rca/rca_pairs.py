"""TRAIN-only relative pair metadata. NumPy helpers; no neural imports at module load."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import shutil
import time
from urllib.request import urlopen
import numpy as np
from real_bank_data import read, save, sha
from full_data import TRAIN_IMAGES, load_stage
from semantic_data import checked_inputs, SemanticContext

SCHEMA='m3_rca_b16_gt_filtered_relative_v1'
MODEL_REVISION='57c216476eefef5ab752ec549e440a49ae4ae5f3'
WEIGHTS_SHA='ec89c7b09c749a60aae3c9cd910516f24b58214a7df060b48962d14c469cfbf0'
PAIR_FILES=('rca_negative_ids.npy','rca_weights.npy','rca_image_ids.npy')
ALIASES={'motorbike':'motorcycle','aeroplane':'airplane','sofa':'couch','pottedplant':'potted plant',
         'diningtable':'dining table','tvmonitor':'tv','hair drier':'hair dryer','cellphone':'cell phone'}
# Conservative ambiguity exclusions; not an exhaustive semantic-equivalence ontology.
GROUPS=[set(s.split('|')) for s in (
    'car|truck|bus|train|motorcycle|bicycle', 'chair|couch|bench|bed|dining table',
    'skis|snowboard|surfboard|skateboard', 'cup|wine glass|bottle|bowl',
    'apple|orange|banana', 'sandwich|hot dog|pizza|cake|donut')]

def canon(s):
    s=' '.join(s.lower().replace('_',' ').split());return ALIASES.get(s,s)

def iou(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    union=np.maximum(0,a[2:]-a[:2]).prod()+np.maximum(0,b[2:]-b[:2]).prod()-inter
    return float(inter/union) if union>0 else 0.

def prompt_categories(texts,categories):
    known={canon(c['name']):c['id'] for c in categories};mapping={}
    for j,t in enumerate(texts):
        # Native v175 object prompts use 'a person' etc. Do not infer relation labels.
        label=t[3:] if t.startswith('an ') else t[2:] if t.startswith('a ') else ''
        if canon(label) in known:mapping[j]=known[canon(label)]
    if not mapping:raise ValueError('No exact native COCO object prompts; inspect cache, do not invent mapping')
    return mapping

def choose_pairs(roi,positive,gt,scores,category_text,category_name):
    """Each gt tuple=(categoryID, normalized xyxy, crowd). Absence alone is never negative."""
    if not any(c==positive and not crowd and iou(roi,b)>=.5 for c,b,crowd in gt):return []
    if any(c==positive and crowd and iou(roi,b)>=.1 for c,b,crowd in gt):return []
    positive_name=canon(category_name[positive]);chosen=[]
    for category,text_id in category_text.items():
        if category==positive:continue
        name=canon(category_name[category])
        if any(positive_name in g and name in g for g in GROUPS):continue
        matches=[(b,crowd) for c,b,crowd in gt if c==category]
        if not matches or not any(not crowd for _,crowd in matches):continue
        if any(iou(roi,b)>=.1 for b,_ in matches):continue
        margin=float(scores[positive]-scores[category])
        if margin>=.01:chosen.append((text_id,float(np.clip(margin/.1,.1,1)),margin,float(scores[category])))
    return sorted(chosen,key=lambda z:(-z[3],z[0]))[:3]

def normalized_projection(cls,ln_weight,ln_bias,projection):
    cls=np.asarray(cls,np.float32)
    x=(cls-cls.mean(-1,keepdims=True))/np.sqrt(cls.var(-1,keepdims=True)+1e-5)
    x=(x*ln_weight+ln_bias)@projection.T
    if not np.isfinite(x).all() or np.any(np.linalg.norm(x,axis=-1)<1e-8):raise ValueError('Invalid CLS projection')
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def build(cfg):
    """CPU preparation, USER RUNS. Loads three frozen official tensors, never a CLIP encoder."""
    import h5py
    import torch
    from rca_annotations import annotations_for
    started=time.monotonic();deadline=started+cfg.get('pair_prepare_seconds',14400)
    out=Path(cfg['output']);data,_,meta=load_stage(cfg['stage'])
    inv,native,cohort,texts,vectors,prompt_manifest,_,bank_package=checked_inputs(cfg)
    if (prompt_manifest['model'],prompt_manifest['revision'])!=('openai/clip-vit-base-patch16',MODEL_REVISION):raise ValueError('Teacher/text CLIP checkpoint spaces differ')
    ids=np.array(data['ids'][:TRAIN_IMAGES]);wanted=set(map(int,ids))
    if wanted!=set(cohort['train']) or wanted&set(cohort['val']):raise ValueError('TRAIN-only identity mismatch')
    images,annotations,categories,ann_origin=annotations_for(wanted,dict(output=str(out),coco_root=str(Path(cfg['dataset_json']).parent),annotation_source=cfg.get('annotation_source','')),deadline)
    # The sealed vector table includes VALID-native strings: candidates must actually occur in TRAIN.
    lookup={t:j for j,t in enumerate(texts)};train_text_ids=set()
    with (native/'prompt_links.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if time.monotonic()>deadline:raise TimeoutError('TRAIN object vocabulary deadline')
            row=json.loads(line)
            if row['coco_id'] in wanted:
                if row['group']!='train':raise ValueError('Wrong TRAIN object vocabulary group')
                train_text_ids.update(lookup[o['text']] for o in row['objects'])
    mapping={t:c for t,c in prompt_categories(texts,categories).items() if t in train_text_ids};category_text={}
    if not mapping:raise ValueError('No TRAIN object vocabulary')
    for text_id,category in sorted(mapping.items()):category_text.setdefault(category,text_id)
    names={c['id']:c['name'] for c in categories};category_ids=sorted(category_text)
    # Pin the full artifact before safely loading official weights. No model instantiated.
    supplied=cfg.get('clip_weights','');weights=Path(supplied) if supplied else out/'assets/clip_b16_pytorch_model.bin'
    weights.parent.mkdir(parents=True,exist_ok=True)
    url=f'https://huggingface.co/openai/clip-vit-base-patch16/resolve/{MODEL_REVISION}/pytorch_model.bin'
    if not weights.is_file():
        print('CPU: downloading pinned official CLIP weights for CLS projection only.',flush=True)
        with urlopen(url,timeout=120) as response,weights.open('xb') as target:
            while block:=response.read(4<<20):
                if time.monotonic()>deadline:raise TimeoutError('Teacher asset deadline')
                target.write(block)
    if sha(weights)!=WEIGHTS_SHA:raise ValueError('Wrong/incomplete CLIP weight artifact; no retry')
    tensors=torch.load(weights,map_location='cpu',weights_only=True)
    take=lambda key: tensors[key].detach().float().numpy().copy()
    lnw,lnb,proj=take('vision_model.post_layernorm.weight'),take('vision_model.post_layernorm.bias'),take('visual_projection.weight')
    del tensors
    if lnw.shape!=(768,) or lnb.shape!=(768,) or proj.shape!=(512,768):raise ValueError('Not B16 pooled projection')
    # Read CLS only, TRAIN rows only, file-sorted to reduce H5 random IO. No full patch copy.
    scores=np.empty((TRAIN_IMAGES,len(category_ids)),np.float32);loc=np.asarray(data['locations'][:TRAIN_IMAGES]);text_matrix=vectors[[category_text[c] for c in category_ids]]
    for file,source in enumerate(meta['sources']):
        positions=np.flatnonzero(loc[:,0]==file);positions=positions[np.argsort(loc[positions,1])]
        if not len(positions):continue
        with h5py.File(source['path'],'r') as f:
            for start in range(0,len(positions),256):
                if time.monotonic()>deadline:raise TimeoutError('CLS-only reading deadline')
                pos=positions[start:start+256];rows=loc[pos,1]
                cls=f['features'][rows,0,:].astype(np.float32)
                scores[pos]=normalized_projection(cls,lnw,lnb,proj)@text_matrix.T
                if start%5120==0:print('CPU TRAIN CLS',file,start,'/',len(positions),flush=True)
    if not np.isfinite(scores).all():raise ValueError('Incomplete teacher scores')
    index={int(v):j for j,v in enumerate(ids)};negative=np.zeros((TRAIN_IMAGES,8,3),np.int16);weight=np.zeros_like(negative,dtype=np.float32)
    counts=Counter();classes=Counter();seen=set();examples=[];margins=[]
    with (native/'prompt_links.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            if time.monotonic()>deadline:raise TimeoutError('Pair metadata deadline')
            row=json.loads(line);identity=row['coco_id']
            if identity not in wanted:continue
            if row['group']!='train' or identity in seen:raise ValueError('Foreign/duplicate TRAIN prompt')
            seen.add(identity);j=index[identity];im=images[identity]
            if row['filename']!=im['file_name']:raise ValueError('Filename mismatch')
            width,height=im['width'],im['height'];gt=[]
            for a in annotations[identity]:
                x,y,w,h=a['bbox'];gt.append((a['category_id'],[max(0,x/width),max(0,y/height),min(1,(x+w)/width),min(1,(y+h)/height)],a['iscrowd']))
            bycat={c:float(scores[j,k]) for k,c in enumerate(category_ids)}
            for slot,obj in enumerate(row['objects']):
                counts['native_slots']+=1
                text_id=lookup[obj['text']];positive=mapping.get(text_id)
                if positive is None or canon(obj['label'])!=canon(names[positive]):counts['unmapped_slots']+=1;continue
                pairs=choose_pairs(obj['roi_bbox'],positive,gt,bycat,category_text,names)
                if pairs:counts['eligible_slots']+=1;classes[names[positive]]+=1
                for k,(tid,w,margin,_) in enumerate(pairs):
                    negative[j,slot,k]=tid;weight[j,slot,k]=w;margins.append(margin)
                    if len(examples)<30:examples.append(dict(coco_id=identity,slot=slot,positive=obj['text'],negative=texts[tid],margin=margin,weight=w))
    if seen!=wanted:raise ValueError('Missing TRAIN native rows')
    if len(margins)<100 or np.mean(margins)<=0:raise ValueError('Insufficient reliable relative pairs; no train fallback')
    np.save(out/PAIR_FILES[0],negative);np.save(out/PAIR_FILES[1],weight);np.save(out/PAIR_FILES[2],ids)
    provenance=dict(schema=SCHEMA,producer_sha256={n:sha(Path(__file__).with_name(n)) for n in ('rca_pairs.py','rca_annotations.py')},train_images=TRAIN_IMAGES,eligible_images=int((weight>0).any((1,2)).sum()),pairs=len(margins),counts=dict(counts),positive_classes=dict(classes),mean_teacher_margin=float(np.mean(margins)),
        native_files=inv['cache_files'],bank_files=bank_package['files'],dataset_sha256=meta['dataset_sha256'],text_revision=prompt_manifest['revision'],text_model=prompt_manifest['model'],
        visual_profile=meta['feature_profile'],raw_sources=meta['sources'],annotation_source=ann_origin,teacher=dict(model='openai/clip-vit-base-patch16',revision=MODEL_REVISION,weights_sha256=WEIGHTS_SHA,encoder_executed=False,raw_CLS_compatibility='cache model_revision absent; assumed same official weights, not independently verified'),
        candidate_train_text_ids=sorted(mapping),files_sha256={n:sha(out/n) for n in PAIR_FILES},examples=examples,heldout_labels_used=False,test_features_used=False)
    save(out/'rca_pairs_manifest.json',provenance)
    print('TRAIN pair cache COMPLETE',provenance['pairs'],'pairs; eligible images',provenance['eligible_images'],flush=True)

def stage_pairs(cfg):
    stage=Path(cfg['stage']);out=Path(cfg['output']);data,_,meta=load_stage(stage)
    supplied=cfg.get('rca_cache_root','');roots=[Path(supplied)] if supplied else [p.parent for p in Path('/kaggle/input').rglob('rca_pairs_manifest.json')]
    roots=[p for p in roots if (p/'rca_pairs_manifest.json').is_file() and read(p/'rca_pairs_manifest.json').get('schema')==SCHEMA]
    if len(roots)!=1:raise ValueError('Attach CPU pair-cache output and set RCA_CACHE_ROOT to its exact directory')
    root=roots[0];m=read(root/'rca_pairs_manifest.json')
    if m.get('producer_sha256')!={n:sha(Path(__file__).with_name(n)) for n in ('rca_pairs.py','rca_annotations.py')}:raise ValueError('Pair-cache producer differs from sealed RCA recipe')
    if m['heldout_labels_used'] or m['test_features_used'] or m['train_images']!=TRAIN_IMAGES or m['pairs']<100:raise ValueError('Wrong pair-cache scope')
    sem=meta['semantic']
    if m['native_files']!=sem['prompt_cache'] or m['bank_files']!=sem['bank_cache'] or m['dataset_sha256']!=meta['dataset_sha256'] or m['visual_profile']!=meta['feature_profile'] or m['raw_sources']!=meta['sources']:
        raise ValueError('Pair-cache source identity differs from current visual/native sources')
    if m['text_revision']!=sem['text_revision'] or m['text_revision']!=MODEL_REVISION or m['teacher']['weights_sha256']!=WEIGHTS_SHA:raise ValueError('Changed teacher/text revision')
    for name in PAIR_FILES:
        if sha(root/name)!=m['files_sha256'][name]:raise ValueError('Changed RCA cache '+name)
    ids=np.load(root/PAIR_FILES[2],allow_pickle=False);neg=np.load(root/PAIR_FILES[0],mmap_mode='r',allow_pickle=False);w=np.load(root/PAIR_FILES[1],mmap_mode='r',allow_pickle=False)
    if not np.array_equal(ids,data['ids'][:TRAIN_IMAGES]) or neg.shape!=(TRAIN_IMAGES,8,3) or neg.dtype!=np.int16 or w.shape!=neg.shape or w.dtype!=np.float32:
        raise ValueError('Wrong pair array shape/order/dtype')
    if not np.isfinite(w).all() or np.any((w<0)|(w>1)) or np.any((neg<0)|(neg>=410)) or np.count_nonzero(w)!=m['pairs']:raise ValueError('Invalid pair values/count')
    active=np.load(stage/'sem_object_valid.npy',mmap_mode='r',allow_pickle=False)[:TRAIN_IMAGES]
    if np.any((w>0)&~active[...,None]):raise ValueError('Pair attached to padded object slot')
    positive=np.load(stage/'sem_object_text_id.npy',mmap_mode='r',allow_pickle=False)[:TRAIN_IMAGES]
    if np.any((neg==positive[...,None])&(w>0)) or not np.isin(neg[w>0],m['candidate_train_text_ids']).all():raise ValueError('Self-negative or foreign candidate text')
    for name in PAIR_FILES:shutil.copy2(root/name,stage/name)
    save(stage/'rca_pairs_manifest.json',m);meta['rca']=dict(manifest_sha256=sha(stage/'rca_pairs_manifest.json'),schema=SCHEMA,pairs=m['pairs'])
    meta['files_sha256'].update({n:sha(stage/n) for n in (*PAIR_FILES,'rca_pairs_manifest.json')})
    save(stage/'manifest.json',meta);save(out/'stage_summary.json',meta);save(out/'rca_pairs_manifest.json',m)

class RCAContext(SemanticContext):
    def __init__(self,stage):
        super().__init__(stage)
        self.negative=np.load(Path(stage)/PAIR_FILES[0],mmap_mode='r',allow_pickle=False)
        self.weight=np.load(Path(stage)/PAIR_FILES[1],mmap_mode='r',allow_pickle=False)
    def training(self,data,events,device):
        import torch
        indices=np.asarray(data['caption_image'][events])
        if np.any((indices<0)|(indices>=TRAIN_IMAGES)):raise ValueError('RCA requested outside TRAIN')
        p=self.images(indices,device)
        p['rca_negative_text']=torch.from_numpy(np.array(self.text[self.negative[indices]],copy=True)).to(device)
        p['rca_weight']=torch.from_numpy(np.array(self.weight[indices],copy=True)).to(device)
        return p

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();build(read(a.config))
