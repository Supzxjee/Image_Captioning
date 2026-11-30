"""CPU official annotation streaming; SHA locks inherited from run_grounding_audit.py."""
from collections import defaultdict
import hashlib
from pathlib import Path
import time
from urllib.request import urlopen
import zipfile
from audit_data import sha

URL='https://s3.amazonaws.com/images.cocodataset.org/annotations/annotations_trainval2014.zip'
ARCHIVE_SHA='031296bbc80c45a1d1f76bf9a90ead27e94e99ec629208449507a4917a3bf009'
MEMBERS={'train':'777ef504abfeba349930485bb32ecd5b6529129a3e010f7852e1437cb049b732',
         'val':'e1b4d1bc54906827b1a029981b1c77f2088bd4462569b7615db7929070c3ab47'}


def annotations_for(wanted,cfg,deadline):
    import ijson
    out=Path(cfg['output']);root=Path(cfg['coco_root'])
    supplied=Path(cfg['annotation_source']) if cfg.get('annotation_source') else None
    search=supplied if supplied and supplied.is_dir() else root
    if supplied and not supplied.exists():raise FileNotFoundError('Correct ANNOTATION_SOURCE or leave blank')
    direct={split:list(search.rglob(f'instances_{split}2014.json')) for split in MEMBERS}
    use_direct=all(len(v)==1 for v in direct.values()) and not (supplied and supplied.is_file())
    archive=None;handle=None;origin={}
    if not use_direct:
        candidates=[supplied] if supplied and supplied.is_file() else list(root.rglob('annotations_trainval2014.zip'))
        if len(candidates)>1:raise ValueError('Multiple annotation archives; set ANNOTATION_SOURCE exactly')
        archive=candidates[0] if candidates else out/'assets/annotations_trainval2014.zip'
        archive.parent.mkdir(parents=True,exist_ok=True)
        if not archive.is_file():
            print('Downloading official COCO annotation archive only; no model.',flush=True)
            with urlopen(URL,timeout=60) as response,archive.open('xb') as target:
                while block:=response.read(4<<20):
                    if time.monotonic()>deadline:raise TimeoutError('Annotation download cap; preserve partial archive')
                    target.write(block)
        if sha(archive)!=ARCHIVE_SHA:raise ValueError('Wrong/incomplete official annotation archive; no automatic retry')
        handle=zipfile.ZipFile(archive);origin=dict(url=URL,archive_path=str(archive),archive_sha256=ARCHIVE_SHA)
    images={};annotations=defaultdict(list);categories=None;seals={}
    try:
        for split,expected in MEMBERS.items():
            name=f'annotations/instances_{split}2014.json'
            opener=(lambda p=direct[split][0]:p.open('rb')) if use_direct else (lambda n=name:handle.open(n))
            digest=hashlib.sha256()
            with opener() as stream:
                for block in iter(lambda:stream.read(4<<20),b''):digest.update(block)
            if digest.hexdigest()!=expected:raise ValueError('Changed official member '+name)
            seals[name]=expected
            for section in ('categories','images','annotations'):
                if time.monotonic()>deadline:raise TimeoutError('Annotation streaming cap')
                with opener() as stream:
                    values=ijson.items(stream,section+'.item',use_float=True)
                    if section=='categories':
                        current=list(values)
                        if categories is not None and categories!=current:raise ValueError('Category dictionaries differ')
                        categories=current
                    else:
                        for row in values:
                            identity=row['id'] if section=='images' else row['image_id']
                            if identity not in wanted:continue
                            if section=='images':
                                if identity in images:raise ValueError('Duplicate annotation image ID')
                                images[identity]={k:row[k] for k in ('id','file_name','width','height')}
                            else:annotations[identity].append({k:row[k] for k in ('id','category_id','bbox','iscrowd')})
            print('Official instances',split,'filtered to selected TRAIN IDs.',flush=True)
    finally:
        if handle is not None:handle.close()
    if set(images)!=set(wanted) or len(categories)!=80:raise ValueError('Missing images or wrong COCO categories')
    return images,annotations,categories,dict(**origin,members=seals,direct_files=use_direct)
