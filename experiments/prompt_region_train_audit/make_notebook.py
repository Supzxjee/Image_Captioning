"""Host-only literal packaging. Never execute a notebook or the data audit here."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
NAME='NATIVE_PROMPT_REGION_TRAIN_AUDIT_CPU.ipynb'


def build():
    names=('audit_data.py','coco_annotations.py','review_page.py','run_audit.py','PROMPT175_LOCK.json','PROTOCOL.md')
    payload={n:(HERE/n).read_text(encoding='utf-8') for n in names}
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
    for n,s in payload.items():
        if n.endswith('.py'):compile(s,n,'exec')
    previous=HERE.parent/'m3_null_prompt/M3_NULL_PROMPT_PILOT500_V202_2GPU.ipynb'
    nb=json.loads(previous.read_text(encoding='utf-8'))
    helpers=''.join(nb['cells'][2]['source']).replace('M3 pilot active;','CPU prompt/region audit active;')
    header=(HERE/'notebook_config.py').read_text(encoding='utf-8')
    header+='\nSOURCE_PAYLOADS='+repr(payload)+'\nSOURCE_SHA256='+repr(hashes)+'\n'
    sources=[('markdown',(HERE/'NOTEBOOK_GUIDE.md').read_text(encoding='utf-8')),('code',header),
             ('code',helpers),('code',(HERE/'notebook_run.py').read_text(encoding='utf-8'))]
    cells=[]
    for i,(kind,text) in enumerate(sources):
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,f'cell{i}','exec');cell.update(execution_count=None,outputs=[])
        cells.append(cell)
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),
         language_info=dict(name='python'),kaggle=dict(accelerator='none',isInternetEnabled=True)))
    path=HERE/NAME;path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(source_sha256=hashes,
         notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),CPU_only=True,
         annotation_source='Official COCO hashes inherited from experiments/csa_paper/run_grounding_audit.py',
         model_or_real_data_audit_executed=False),indent=2)+'\n',encoding='utf-8')
    print(NAME,len(payload),'payloads; not run')


if __name__=='__main__':build()
