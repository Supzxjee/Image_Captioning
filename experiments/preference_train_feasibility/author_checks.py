"""Host packaging/stdlib fixture checks only; never import a neural/scorer module."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from make_notebook import build,block,literals,HERE,NAME


def run():
    nb,payload,manifest=build();checks=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        checks.append(name)
    for name,source in payload.items():
        check('payload SHA '+name,hashlib.sha256(source.encode()).hexdigest()==manifest['payload_sha256'][name])
        if name.endswith('.py'):compile(source,name,'exec')
    check('notebook source below Kaggle1MB',manifest['notebook_bytes']<950000 and manifest['code_bytes']<950000)
    for c in nb['cells']:
        if c['cell_type']=='code':
            compile(''.join(c['source']),'cell','exec')
            check('empty execution/output',c['execution_count'] is None and c['outputs']==[])
    parent=json.loads((HERE.parent/'yolo_object_supplement/YOLO_OBJECT_SUPPLEMENT_V202_VALID1000_2GPU.ipynb').read_text(encoding='utf-8'))
    old=literals(''.join(parent['cells'][1]['source']))['SOURCE_PAYLOADS']
    for name in manifest['unchanged_parent_files']:check('unchanged runtime '+name,payload[name]==old[name])
    for name in ('ARRAYS','SemanticContext'):
        check('unchanged extracted semantic '+name,block(payload['semantic_data.py'],name)==block(old['semantic_data.py'],name))
    full=(HERE.parent/'beam_scst_epoch1/full_epoch_data.py').read_text(encoding='utf-8')
    check('unchanged FullTrain class',block(payload['full_epoch_data.py'],'FullTrain')==block(full,'FullTrain'))
    # All project imports in the delivered payload must resolve without a repo checkout.
    known=set(old)|{'audit_common.py','full_epoch_data.py','coco_annotations.py'}
    for name,text in payload.items():
        if not name.endswith('.py'):continue
        for n in ast.walk(ast.parse(text)):
            imports=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) and not n.level else []
            for module in imports:
                path=(module or '').replace('.','/')+'.py'
                if path in known:check('local import closure '+name+' -> '+path,path in payload)
    spec=importlib.util.spec_from_file_location('manual_fixture',HERE/'manual_review.py')
    review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)
    # Tiny static HTML fixture: mock text only, no real photo/model/dataset/scorer.
    with tempfile.TemporaryDirectory(prefix='preference-author-') as tmp:
        path=Path(tmp)/'review.html'
        review.page([dict(pair_id='fixture',image_id=1,A='a dog <script>',B='a cat',image_data=None)],path,'review-fixture','cohort-fixture','primary')
        html=path.read_text(encoding='utf-8')
        check('script-breaking caption escaped','a dog <script>' not in html and '\\u003cscript>' in html)
        check('no automatic chosen/rejected labels in blind page','chosen_side' not in html and 'cider_raw' not in html)
        check('review defaults unanswered',"value:''" not in html or "choice:''" in html)
        script=html.split('<script>',1)[1].split('</script>',1)[0];js=Path(tmp)/'review.js';js.write_text(script,encoding='utf-8')
        result=subprocess.run(['node','--check',str(js)],capture_output=True,text=True)
        check('offline review JavaScript parses',result.returncode==0)
    # Standard-library tests deliberately cannot import Torch/scorers at host.
    result=subprocess.run([sys.executable,str(HERE/'test_audit.py')],capture_output=True,text=True)
    print(result.stderr)
    check('13 stdlib regression checks',result.returncode==0 and 'Ran 13 tests' in result.stderr)
    result=dict(status='HOST_STATIC_AND_STDLIB_PASS',checks=len(checks),passed=checks,
        regression_tests=13,notebook_sha256=manifest['notebook_sha256'],
        model_or_cuda_executed=False,real_data_read=False,real_scorer_or_Java_executed=False,
        Kaggle_API_called=False,HTML_visual_browser_tested=False,
        pending=['Kaggle CUDA/runtime imports','exact private API access','mounted cache mapping and data checks',
                 'TRAIN reference/CHAIR union compatibility','actual scorer fixture and fixed-IDF values',
                 'real frozen beam generation','real offline image availability and human labels'])
    (HERE/'CHECKS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(result['status'],result['checks'],'packaging checks +13 stdlib tests')


if __name__=='__main__':run()
