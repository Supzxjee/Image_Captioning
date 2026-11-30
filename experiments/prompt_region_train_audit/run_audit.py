"""USER-RUN CPU native-pair inspection. No model, inference, training or scorer."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import io
import re
from pathlib import Path
import time
from urllib.request import urlopen
import zipfile
from audit_data import read,save,sha,load_native,measurements,review_selection,SEED
from coco_annotations import annotations_for
from review_page import create


def fetch_image(identity,meta,root,out,deadline):
    from PIL import Image
    filename=meta['file_name']
    match=re.fullmatch(r'COCO_(train|val)2014_([0-9]{12})[.]jpg',filename)
    if not match or int(match.group(2))!=identity:raise ValueError('Unexpected official COCO filename')
    split=match.group(1)+'2014';url=f'https://s3.amazonaws.com/images.cocodataset.org/{split}/{filename}'
    try:
        if time.monotonic()>deadline-30:raise TimeoutError('Image review budget reached')
        raw=None;origin=None
        for candidate in (root/filename,root/split/filename,root/'images'/split/filename,root/split/split/filename):
            if candidate.is_file():raw=candidate.read_bytes();origin=str(candidate);break
        if raw is None:
            # Read just the named image, never extract/copy a full image archive.
            for archive in (root/(split+'.zip'),root/'images'/(split+'.zip')):
                if not archive.is_file():continue
                with zipfile.ZipFile(archive) as z:
                    names=[n for n in (filename,split+'/'+filename) if n in z.namelist()]
                    if len(names)!=1:raise ValueError('Image archive member missing/ambiguous')
                    raw=z.read(names[0]);origin=str(archive)+'!'+names[0]
                break
        if raw is None:
            with urlopen(url,timeout=35) as response:raw=response.read(10*1024**2+1)
            origin=url
        if len(raw)>10*1024**2:raise ValueError('Unexpected image larger than10MiB')
        with Image.open(io.BytesIO(raw)) as image:
            if image.size!=(meta['width'],meta['height']):raise ValueError('Image dimensions differ from official annotation')
            image=image.convert('RGB');image.thumbnail((800,800))
            name='images/'+filename;image.save(out/name,'JPEG',quality=82,optimize=True)
        return dict(ok=True,filename=filename,source=origin,source_sha256=hashlib.sha256(raw).hexdigest(),
                    thumbnail=name,thumbnail_sha256=sha(out/name),official_width=meta['width'],official_height=meta['height'])
    except Exception as error:
        return dict(ok=False,filename=filename,source=url,error=type(error).__name__+': '+str(error),thumbnail=None)


def run(cfg):
    out=Path(cfg['output']);started=time.monotonic();deadline=started+cfg['wall_seconds']
    save(out/'phase.json',dict(phase='native_metadata',complete=False))
    rows,karpathy,source=load_native(cfg)
    save(out/'cohort.json',dict(seed=SEED,split='Karpathy TRAIN/restval only',ids=source['selected_train_ids'],
         source_split_counts=dict(Counter(v['source_split'] for v in karpathy.values()))))
    print('Selected200TRAIN images, including empty prompt images.',flush=True)
    images,annotations,categories,gt_source=annotations_for(set(source['selected_train_ids']),cfg,deadline)
    objects,relations=measurements(rows,images,annotations,categories)
    cases=review_selection(objects,relations)
    case_id_hash=hashlib.sha256('\n'.join(r['case_id'] for r in cases).encode()).hexdigest()
    save(out/'native_records.json',rows);save(out/'objects.json',objects);save(out/'relations.json',relations)
    save(out/'review_cases.json',cases)
    save(out/'filtered_annotations.json',dict(images=images,annotations=dict(annotations),categories=categories))
    save(out/'source_receipt.json',dict(prompt=source,annotations=gt_source,review_cohort_sha256=case_id_hash,
         scope='Original native TRAIN pairs only; no generated pairs or model execution'))
    save(out/'phase.json',dict(phase='review_images',complete=False))
    (out/'images').mkdir()
    wanted=sorted({r['coco_id'] for r in cases});image_results={}
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(fetch_image,i,images[i],Path(cfg['coco_root']),out,deadline):i for i in wanted}
        for completed,future in enumerate(as_completed(futures),1):
            identity=futures[future];image_results[str(identity)]=future.result()
            if completed%10==0:print('Prepared review image',completed,'/',len(wanted),flush=True)
    save(out/'image_receipt.json',image_results)
    create(cases,image_results,out,case_id_hash)
    status=Counter(r['annotation_status'] for r in objects)
    failures=[i for i,v in image_results.items() if not v['ok']]
    summary=dict(status='NATIVE_TRAIN_PROMPT_REGION_AUDIT_COMPLETE',metadata_complete=True,
         review_images_complete=not failures,images=len(rows),native_object_slots=len(objects),native_relation_slots=len(relations),
         images_without_objects=sum(not r['objects'] for r in rows),images_without_relations=sum(not r['relations'] for r in rows),
         object_annotation_support=dict(status),possible_unique_instance_difference=sum(r['different_unique_GT_instances'] for r in objects),
         review_cases=dict(object=sum(r['kind']=='object' for r in cases),relation=sum(r['kind']=='relation' for r in cases)),
         review_image_failures=failures,review_cohort_sha256=case_id_hash,seconds=time.monotonic()-started,
         training=False,model_executed=False,metric_scorer_executed=False,test_or_valid_cases_used=False,
         human_labels_created=False,automatic_negative_labels_created=False,
         limitations=['Missing annotation overlap is UNCONFIRMED, not visual absence or a false prompt.',
                     'Object annotation cannot determine relation/action truth.',
                     'Stratified review cases enrich uncertain examples; no unbiased precision estimate.',
                     'No caption generation or causal attribution of current model errors in this audit.'],
         next='Review exact native pairs/images and manual labels before choosing any compatibility module/training.')
    save(out/'summary.json',summary)
    save(out/'review_labels_template.json',dict(schema='native_prompt_region_train_labels_v1',cohort_sha256=case_id_hash,
         reviewer='',annotation_assisted=True,labels=[dict(case_id=r['case_id'],coco_id=r['coco_id'],kind=r['kind'],label='',notes='') for r in cases]))
    save(out/'phase.json',dict(phase='complete',complete=True))
    print('CPU AUDIT:',summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');a=p.parse_args();run(read(a.config))
