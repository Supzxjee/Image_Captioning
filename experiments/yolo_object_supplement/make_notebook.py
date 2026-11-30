"""Host literal packaging only. Do not import or execute any neural source."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
NAME='YOLO_OBJECT_SUPPLEMENT_V202_VALID1000_2GPU.ipynb'


def literals(source):
    result={}
    for node in ast.parse(source).body:
        if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
            try:result[node.targets[0].id]=ast.literal_eval(node.value)
            except (ValueError,TypeError):pass
    return result


def build():
    parent=HERE.parent/'m3_null_prompt/M3_NULL_PROMPT_PILOT500_V202_2GPU.ipynb'
    nb=json.loads(parent.read_text(encoding='utf-8'));values=literals(''.join(nb['cells'][1]['source']))
    available=values['SOURCE_PAYLOADS'].copy()
    for name in ('experiment_data.py','run_compare.py','score_compare.py','test_experiment.py','VALID_LOCK.json','TEXT_VECTOR_LOCK.json','PROTOCOL.md'):
        available[name]=(HERE/name).read_text(encoding='utf-8')
    for folder,names in [('prompt_region_coverage',('coverage_data.py',)),('prompt_region_train_audit',('audit_data.py','PROMPT175_LOCK.json')),('csa_paper',('prompt_adapter_data.py','grounding_labels.py'))]:
        for name in names:available[name]=(HERE.parent/folder/name).read_text(encoding='utf-8')
    for name in ('upt_prompts.py','selected_relation_prompts.py','supervised_relations.py','upt_action_text.py'):
        available['captioning/'+name]=(ROOT/'captioning'/name).read_text(encoding='utf-8')
    pending=['experiment_data.py','run_compare.py','score_compare.py','test_experiment.py','cuda_runtime_guard.py',
             'VALID_LOCK.json','TEXT_VECTOR_LOCK.json','PROMPT175_LOCK.json','CACHE_PARTS.json','PROTOCOL.md']
    payload={}
    while pending:
        name=pending.pop()
        if name in payload:continue
        text=available[name];payload[name]=text
        if not name.endswith('.py'):continue
        module=name[:-3].replace('/','.')
        for node in ast.walk(ast.parse(text)):
            imports=[]
            if isinstance(node,ast.Import):imports=[a.name for a in node.names]
            if isinstance(node,ast.ImportFrom):
                prefix='.'.join(module.split('.')[:-node.level]) if node.level else ''
                imports=['.'.join(p for p in (prefix,node.module or '') if p)]
            for imported in imports:
                path=imported.replace('.','/')+'.py'
                if path in available:pending.append(path)
                parent_path=imported.rsplit('.',1)[0].replace('.','/')+'/__init__.py'
                if parent_path in available:pending.append(parent_path)
    # Data helpers carry dormant JSON access paths; include the original sealed profiles they name.
    for name in ('SMOKE_SOURCE.json','TEST199_LOCK.json','PROMPT_TEST_PREPARATION_RESULT.json'):
        if name in available:payload[name]=available[name]
    hashes={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()}
    config=(HERE/'notebook_config.py').read_text(encoding='utf-8')+'\nSOURCE_PAYLOADS='+repr(payload)+'\nSOURCE_SHA256='+repr(hashes)+'\nROUTING_PREFLIGHT='+repr(values['ROUTING_PREFLIGHT'])+'\n'
    helpers=''.join(nb['cells'][2]['source']).replace('M3 pilot active;','Frozen VALID comparison active;')
    runner=(HERE/'notebook_run.py').read_text(encoding='utf-8')
    cells=[]
    for kind,text in [('markdown',(HERE/'NOTEBOOK_GUIDE.md').read_text(encoding='utf-8')),('code',config),('code',helpers),('code',runner)]:
        cell=dict(cell_type=kind,metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,'cell','exec');cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    notebook=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata=dict(kernelspec=dict(display_name='Python 3',language='python',name='python3'),language_info=dict(name='python'),kaggle=dict(accelerator='nvidiaTeslaT4',isInternetEnabled=True)))
    path=HERE/NAME;path.write_text(json.dumps(notebook,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(dict(source_sha256=hashes,notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        unchanged_parent_sources=[n for n in payload if values['SOURCE_PAYLOADS'].get(n)==payload[n]],model_or_scorer_executed=False),indent=2)+'\n',encoding='utf-8')
    print(NAME,len(payload),'payloads; not run')


if __name__=='__main__':build()
