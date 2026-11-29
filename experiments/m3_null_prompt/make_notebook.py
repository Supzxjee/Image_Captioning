"""Host-only packaging: parse inherited literal payloads; never import neural code."""
import ast
import copy
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/'beam_scst_epoch2/BEAM_SCST_EPOCH2_FROM_V199_VALID_TEST_RERANK_2GPU.ipynb'
NAME='M3_NULL_PROMPT_PILOT500_V202_2GPU.ipynb'


def literals(source):
    result={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            try:result[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    return result


def build():
    parent=json.loads(PARENT.read_text(encoding='utf-8'))
    values=literals(''.join(parent['cells'][1]['source']))
    payload=values['TRAIN_PAYLOADS'].copy()
    for name in ('run_epoch2.py','epoch2_contract.py','EPOCH2_PROTOCOL.md','PARENT_CHECKPOINT_RECEIPT.json'):
        del payload[name]
    for name in ('null_attention.py','pilot_data.py','run_pilot.py','score_pilot.py','PROTOCOL.md'):
        payload[name]=(HERE/name).read_text(encoding='utf-8')
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
    for name,s in payload.items():
        if name.endswith('.py'):compile(s,name,'exec')
    header=(HERE/'notebook_config.py').read_text(encoding='utf-8')
    header+='\nSOURCE_PAYLOADS='+repr(payload)+'\nSOURCE_SHA256='+repr(hashes)+'\n'
    header+='ROUTING_PREFLIGHT='+repr(values['ROUTING_PREFLIGHT'])+'\n'
    helpers=''.join(parent['cells'][2]['source']).replace('Epoch2 train/evaluation active;','M3 pilot active;').replace('TEST parent cap','Pilot parent cap').replace('TEST parent/phase cap exceeded','Pilot parent/phase cap exceeded')
    nb=copy.deepcopy(parent)
    nb['cells'][0]['source']=(HERE/'NOTEBOOK_GUIDE.md').read_text(encoding='utf-8').splitlines(keepends=True)
    nb['cells'][1]['source']=header.splitlines(keepends=True)
    nb['cells'][2]['source']=helpers.splitlines(keepends=True)
    nb['cells'][3]['source']=(HERE/'notebook_run.py').read_text(encoding='utf-8').splitlines(keepends=True)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            compile(''.join(c['source']),f'cell{i}','exec');c['outputs']=[];c['execution_count']=None
    # Parent kernel metadata remains Python3; no stale execution/accelerator output.
    nb['metadata'].pop('widgets',None)
    target=HERE/NAME;target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    manifest=dict(parent_notebook_sha256=hashlib.sha256(PARENT.read_bytes()).hexdigest(),
         notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),source_sha256=hashes,
         inherited_unchanged=[n for n in payload if n not in ('null_attention.py','pilot_data.py','run_pilot.py','score_pilot.py','PROTOCOL.md')],
         source_version='ducanh3/notebook7bc83c4c76/202',
         checkpoint_sha256='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb',
         full_or_partial_training_executed=False,models_or_scorers_executed=False)
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(NAME,len(payload),'payloads; unrun')


if __name__=='__main__':build()
