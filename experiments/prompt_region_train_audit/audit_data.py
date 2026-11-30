"""CPU metadata geometry only; never imports a model, Torch or metric scorer."""
from collections import Counter,defaultdict
import hashlib
import json
import math
from pathlib import Path

SEED=20261130
IMAGES=200
OBJECT_REVIEWS=50
RELATION_REVIEWS=20
DATA_SHA='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d'
ALIASES={'motorbike':'motorcycle','aeroplane':'airplane','sofa':'couch','pottedplant':'potted plant',
         'diningtable':'dining table','tvmonitor':'tv','hair drier':'hair dryer','cellphone':'cell phone'}


def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def save(path,value):Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(4<<20),b''):h.update(b)
    return h.hexdigest()
def key(text):return hashlib.sha256(f'{SEED}:{text}'.encode()).hexdigest()
def canon(label):
    value=' '.join(label.lower().replace('_',' ').split())
    return ALIASES.get(value,value)


def box(value):
    b=list(map(float,value))
    if len(b)!=4 or not all(math.isfinite(x) and 0<=x<=1 for x in b) or b[2]<=b[0] or b[3]<=b[1]:
        raise ValueError('Expected normalized xyxy box')
    return b


def iou(a,b):
    a,b=box(a),box(b)
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    aa=(a[2]-a[0])*(a[3]-a[1]);bb=(b[2]-b[0])*(b[3]-b[1])
    return intersection/(aa+bb-intersection)


def select_images(cohort):
    train,valid,test=(cohort[k] for k in ('train','val','test'))
    if (len(train)!=len(set(train)) or len(train)!=113287 or len(valid)!=len(set(valid))
            or len(valid)!=5000 or test or set(train)&set(valid)):
        raise ValueError('Wrong full native TRAIN/VALID cohort')
    return sorted(train,key=lambda i:key('image/'+str(i)))[:IMAGES]


def load_native(cfg):
    import ijson
    root=Path(cfg['prompt_root']);lock=read(Path(__file__).with_name('PROMPT175_LOCK.json'))
    candidates=[root/'cache_receipt.json'] if (root/'cache_receipt.json').is_file() else list(root.rglob('cache_receipt.json'))
    candidates=[p for p in candidates if sha(p)==lock['cache_receipt_sha256']]
    if len(candidates)!=1:raise ValueError('Mount exactly native csa-prompt-full-karpathy-v175 cache')
    root=candidates[0].parent
    for name,digest in lock['files'].items():
        if sha(root/name)!=digest:raise ValueError('Changed native prompt file '+name)
    cohort=read(root/'cohort.json');chosen=select_images(cohort);wanted=set(chosen)
    if sha(cfg['dataset_json'])!=DATA_SHA:raise ValueError('Changed Karpathy split metadata')
    karpathy={}
    with Path(cfg['dataset_json']).open('rb') as stream:
        for row in ijson.items(stream,'images.item'):
            if int(row['cocoid']) in wanted:
                if row['split'] not in ('train','restval'):raise ValueError('Selected image is not Karpathy TRAIN')
                karpathy[int(row['cocoid'])]=dict(filename=row['filename'],source_split=row['split'])
    if set(karpathy)!=wanted:raise ValueError('Missing selected Karpathy IDs')
    rows={};counts=Counter();seen=set()
    with (root/'prompt_links.jsonl').open(encoding='utf-8') as stream:
        for line in stream:
            row=json.loads(line);identity=row['coco_id'];group=row['group']
            if identity in seen or group not in ('train','val'):raise ValueError('Repeated/foreign native image')
            seen.add(identity);counts[group]+=1
            if identity not in wanted:continue
            if group!='train' or row['filename']!=karpathy[identity]['filename']:
                raise ValueError('Native filename/TRAIN scope changed')
            if len(row['objects'])>8 or len(row['relations'])>3:raise ValueError('M3 native caps differ')
            rows[identity]=row
    if set(rows)!=wanted or counts!=Counter(train=113287,val=5000) or seen!=set(cohort['train']+cohort['val']):
        raise ValueError('Incomplete exact native cache')
    return [rows[i] for i in chosen],karpathy,dict(root=str(root),files_sha256=lock['files'],
         receipt_sha256=lock['cache_receipt_sha256'],Karpathy_sha256=DATA_SHA,selected_train_ids=chosen,
         sampling='SHA256 seed20261130 image-ID order, first200 of all113287TRAIN; includes empty prompt images')


def describe_box(region,label,annotations,categories,width,height):
    region=box(region);same=[];other=[];crowd=0
    for row in annotations:
        category=categories[row['category_id']]
        if row['iscrowd']:
            crowd+=canon(category)==canon(label);continue
        x,y,w,h=map(float,row['bbox'])
        b=[max(0,x/width),max(0,y/height),min(1,(x+w)/width),min(1,(y+h)/height)]
        try:score=iou(region,b)
        except ValueError:continue
        item=dict(annotation_id=row['id'],category=category,box=b,IoU=score)
        other.append(item)
        if canon(category)==canon(label):same.append(item)
    same.sort(key=lambda r:(-r['IoU'],r['annotation_id']));other.sort(key=lambda r:(-r['IoU'],r['annotation_id']))
    supported=[r for r in same if r['IoU']>=.5]
    return dict(max_same_class_IoU=same[0]['IoU'] if same else 0.,
         same_class_present_in_annotations=bool(same),same_class_crowd_annotations=crowd,
         supported=bool(supported),support_annotation_ids=[r['annotation_id'] for r in supported],
         best_unique_same_id=supported[0]['annotation_id'] if len(supported)==1 else None,
         top_same_class=same[:5],top_any_class=other[:3],
         interpretation='Same-class noncrowd GT overlap, not visual truth; missing support is UNCONFIRMED')


def measurements(rows,images,annotations,categories):
    categories={r['id']:r['name'] for r in categories};known={canon(v) for v in categories.values()}
    objects=[];relations=[]
    for row in rows:
        identity=row['coco_id'];meta=images[identity];width,height=meta['width'],meta['height']
        if meta['file_name']!=row['filename']:raise ValueError('COCO image/filename mismatch')
        instances={}
        for slot,obj in enumerate(row['objects']):
            if obj['instance_id'] in instances:raise ValueError('Repeated native instance')
            upt,pooled=box(obj['bbox']),box(obj['roi_bbox'])
            overlap=iou(upt,pooled)
            if not math.isclose(overlap,obj['IoU'],abs_tol=1e-6) or overlap<.5-1e-8:
                raise ValueError('Changed class+IoU native linking contract')
            a=describe_box(upt,obj['label'],annotations[identity],categories,width,height)
            b=describe_box(pooled,obj['label'],annotations[identity],categories,width,height)
            status=('both_supported' if a['supported'] and b['supported'] else
                    'UPT_only_supported' if a['supported'] else 'ROI_only_supported' if b['supported'] else 'unconfirmed_both')
            if canon(obj['label']) not in known:status='unmapped_category'
            unique=a['best_unique_same_id'] is not None and b['best_unique_same_id'] is not None
            item=dict(case_id=f'object/{identity}/{slot}',kind='object',coco_id=identity,filename=row['filename'],
                 width=width,height=height,slot=slot,native_text=obj['text'],native_label=obj['label'],
                 instance_id=obj['instance_id'],roi_index=obj['roi'],UPT_confidence=obj['confidence'],
                 UPT_box=upt,ROI_box=pooled,UPT_ROI_IoU=overlap,annotation_status=status,
                 UPT_annotation=a,ROI_annotation=b,
                 different_unique_GT_instances=bool(unique and a['best_unique_same_id']!=b['best_unique_same_id']),
                 group='train',source_split='train_or_restval',human_label=None)
            objects.append(item);instances[obj['instance_id']]=item
        for slot,relation in enumerate(row['relations']):
            s=instances.get(relation['subject_instance']);o=instances.get(relation['object_instance'])
            if s is None or o is None or s['instance_id']==o['instance_id']:
                raise ValueError('Missing native relation endpoint')
            if relation['subject_roi']!=s['roi_index'] or relation['object_roi']!=o['roi_index']:
                raise ValueError('Relation endpoint ROI identity changed')
            relations.append(dict(case_id=f'relation/{identity}/{slot}',kind='relation',coco_id=identity,
                 filename=row['filename'],width=width,height=height,native_text=relation['text'],
                 native_predicate=relation['predicate'],score=relation['score'],threshold=relation['threshold'],
                 subject=s,object=o,annotation_status='predicate_truth_requires_visual_review',group='train',human_label=None))
    return objects,relations


def review_selection(objects,relations):
    buckets=defaultdict(list)
    for r in objects:
        flag='possible_instance_difference' if r['different_unique_GT_instances'] else r['annotation_status']
        buckets[flag].append(r)
    for values in buckets.values():values.sort(key=lambda r:key(r['case_id']))
    selected=[];image_counts=Counter()
    while len(selected)<OBJECT_REVIEWS:
        before=len(selected)
        for name in sorted(buckets):
            while buckets[name]:
                r=buckets[name].pop(0)
                if image_counts[r['coco_id']]<2:
                    selected.append(r);image_counts[r['coco_id']]+=1;break
            if len(selected)>=OBJECT_REVIEWS:break
        if len(selected)==before:break
    used=set();chosen_rel=[]
    for row in sorted(relations,key=lambda r:key(r['case_id'])):
        if row['coco_id'] not in used:
            chosen_rel.append(row);used.add(row['coco_id'])
        if len(chosen_rel)==RELATION_REVIEWS:break
    return selected+chosen_rel
