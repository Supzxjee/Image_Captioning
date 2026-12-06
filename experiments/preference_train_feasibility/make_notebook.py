"""Host-only source packaging. No notebook, model, CUDA, Java or scorer execution."""
import ast
import base64
import hashlib
import json
from pathlib import Path
import zlib

HERE=Path(__file__).resolve().parent
NAME='PREFERENCE_TRAIN5000_FULL_V202_BEAM5_2GPU.ipynb'


def literals(text):
    values={}
    for n in ast.parse(text).body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
            try:values[n.targets[0].id]=ast.literal_eval(n.value)
            except (TypeError,ValueError):pass
    return values


def block(text,name):
    node=next(n for n in ast.parse(text).body if getattr(n,'name',None)==name
              or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets))
    return '\n'.join(text.splitlines()[node.lineno-1:node.end_lineno])+'\n'


def build():
    old=HERE.parent/'yolo_object_supplement/YOLO_OBJECT_SUPPLEMENT_V202_VALID1000_2GPU.ipynb'
    nb=json.loads(old.read_text(encoding='utf-8'));values=literals(''.join(nb['cells'][1]['source']))
    available=values['SOURCE_PAYLOADS'];names=('csa_patch_model.py','bank_layers.py','semantic_patch_model.py',
        'memory_fusion.py','patch_model.py','patch_beam.py','cuda_runtime_guard.py','CACHE_PARTS.json')
    payload={n:available[n] for n in names}
    original_sem=available['semantic_data.py']
    payload['semantic_data.py']='from pathlib import Path\nimport numpy as np\n\n'+block(original_sem,'ARRAYS')+'\n'+block(original_sem,'SemanticContext')
    full=(HERE.parent/'beam_scst_epoch1/full_epoch_data.py').read_text(encoding='utf-8')
    payload['full_epoch_data.py']='from pathlib import Path\nimport numpy as np\n\n'+block(full,'FullTrain')
    ann=(HERE.parent/'prompt_region_train_audit/coco_annotations.py').read_text(encoding='utf-8')
    payload['coco_annotations.py']=ann.replace('from audit_data import sha','from audit_common import sha')
    for name in ('audit_common.py','prepare_inputs.py','generate_candidates.py','score_candidates.py',
                 'manual_review.py','test_audit.py','PROTOCOL.md'):
        payload[name]=(HERE/name).read_text(encoding='utf-8')
    for name,text in payload.items():
        if name.endswith('.py'):compile(text,name,'exec')
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
    blob=base64.b64encode(zlib.compress(json.dumps(payload,ensure_ascii=False).encode(),9)).decode()
    header=(HERE/'notebook_config.py').read_text(encoding='utf-8')
    header+='\nimport base64,zlib\nSOURCE_PAYLOADS=json.loads(zlib.decompress(base64.b64decode('+repr(blob)+')).decode())\n'
    header+='SOURCE_SHA256='+repr(hashes)+'\nROUTING_PREFLIGHT='+repr(values['ROUTING_PREFLIGHT'])+'\n'
    helper=''.join(nb['cells'][2]['source']).replace('Frozen VALID comparison active;','TRAIN candidate audit active;')
    texts=[('markdown',(HERE/'NOTEBOOK_GUIDE.md').read_text(encoding='utf-8')),('code',header),
           ('code',helper),('code',(HERE/'notebook_run.py').read_text(encoding='utf-8'))]
    cells=[]
    for kind,text in texts:
        c=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,'cell','exec');c.update(execution_count=None,outputs=[])
        cells.append(c)
    result=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
        language_info=dict(name='python'),kaggle=dict(accelerator='nvidiaTeslaT4',isInternetEnabled=True)))
    path=HERE/NAME;raw=(json.dumps(result,ensure_ascii=False,indent=1)+'\n').encode();path.write_bytes(raw)
    code_bytes=sum(len(''.join(c['source']).encode()) for c in cells if c['cell_type']=='code')
    if max(len(raw),code_bytes)>=950000:raise ValueError('Notebook exceeds conservative Kaggle source limit')
    manifest=dict(notebook=NAME,notebook_sha256=hashlib.sha256(raw).hexdigest(),notebook_bytes=len(raw),code_bytes=code_bytes,
        payload_sha256=hashes,unchanged_parent_files=list(names),
        extracted_unchanged_blocks=['semantic_data.ARRAYS','semantic_data.SemanticContext','full_epoch_data.FullTrain'],
        metadata_import_change='coco_annotations: audit_data.sha -> audit_common.sha; same SHA256 function',
        full_patch_copy=False,local_model_or_scorer_executed=False)
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(NAME, len(raw),'bytes;',len(payload),'payloads; packaged, NOT RUN')
    return result,payload,manifest


if __name__=='__main__':build()
