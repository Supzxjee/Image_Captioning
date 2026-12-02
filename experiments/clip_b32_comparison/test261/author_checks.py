"""Offline author checks: static source equality, routing mocks, NumPy fixtures."""
import ast
import contextlib
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import ModuleType,SimpleNamespace
from unittest.mock import patch
from make_notebook import build,HERE,B32,NAME,STATUS,literals

def main():
    nb,payload,old=build();checks=[]
    def check(name,value):
        checks.append(dict(check=name,passed=bool(value)))
        if not value:raise AssertionError(name)
    cells=[''.join(c['source']) for c in nb['cells']]
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(cells[i],str(i),'exec');check('cell'+str(i)+' clean',not c['outputs'] and c['execution_count'] is None)
    vals=literals(cells[1]);check('all source SHA',vals['SOURCE_SHA256']=={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})
    for name,source in payload.items():
        if name.endswith('.py'):ast.parse(source,filename=name)
    check('embedded Python parse',True)
    header=cells[1].split('SOURCE_PAYLOADS =',1)[0];run=cells[3]
    check('exact API source configured',"SOURCE_VERSION='ducanh2403/2-vi-cai-kia-qua-nhieu/261'" in header)
    check('TEST-only input',"clip-vit-b32-test-v-features-mscoco-14/test_visual_features.h5" in header and 'train_visual_features.h5' not in header and 'val_visual_features.h5' not in header)
    check('two GPUs no retries',"--nproc_per_node=2" in run and "--max_restarts=0" in run)
    check('only best.bin API download',"r'(^|/)best[.]bin$'" in run and "'kernels','output',SOURCE_VERSION" in run)
    check('separate CPU phases',all("('"+name+"'," in run for name in ('basic','meteor','spice','chair','combine')))
    check('no language-model token accepted',"token.startswith('sk-')" in run and 'TOKENS.append(token)' in run)
    check('no train/tuning entry',all(s not in payload['run_csa_per_caption_test.py'] for s in ('backward(', 'optimizer.step(', 'model.train(')))
    check('worker only status changed',payload['run_csa_per_caption_test.py']==old['run_csa_per_caption_test.py'].replace("status='BASELINE_MATCHED_PARALLEL3_TEST5000_COMPLETE'","status='"+STATUS+"'"))
    for name in ('score_prompt_test_extra.py','test199_data.py','run_test199.py','saved_quality_data.py'):
        check('unchanged scorer/shared helper '+name,payload[name]==old[name])
    train=json.loads((B32/'BASELINE_V3_SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['source_sha256']
    for name in ('visual_only_model.py','csa_patch_model.py','bank_layers.py','semantic_patch_model.py','memory_fusion.py','patch_model.py','patch_beam.py'):
        check('exact trained model '+name,hashlib.sha256(payload[name].encode()).hexdigest()==train[name])
    nodes=[n for n in ast.parse(run).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='ROUTING_PREFLIGHT']
    check('one effective routing definition',len(nodes)==1)
    class FakeApi:
        def build_kaggle_client(self):raise AssertionError('Network not allowed')
        def kernels_output(self,source,path):
            owner,slug,version=source.split('/')
            with self.build_kaggle_client() as c:
                c.kernels.kernels_api_client.list_kernel_session_output(SimpleNamespace(user_name=owner,kernel_slug=slug,version_label='v'+version))
    packages={n:ModuleType(n) for n in ('kaggle','kaggle.api','kaggle.api.kaggle_api_extended')}
    packages['kaggle.api.kaggle_api_extended'].KaggleApi=FakeApi
    with patch.dict(sys.modules,packages),contextlib.redirect_stdout(io.StringIO()):
        exec(ast.literal_eval(nodes[0].value),{'SOURCE_VERSION':'ducanh2403/2-vi-cai-kia-qua-nhieu/261'})
    check('effective API routing mock PASS',True)
    # Resolve local source imports without importing neural libraries.
    modules={Path(n).stem for n in payload if n.endswith('.py')}
    local={p.stem for folder in (B32, B32.parent/'clip_patch_baseline', B32.parent/'csa_paper', HERE) for p in folder.glob('*.py')}
    pending=['baseline_test_data','run_csa_per_caption_test','visual_only_model','test_b32_baseline_test'];seen=set()
    while pending:
        name=pending.pop()
        if name in seen:continue
        assert name in modules,name
        seen.add(name)
        for node in ast.walk(ast.parse(payload[name+'.py'])):
            targets=[n.name.split('.')[0] for n in node.names] if isinstance(node,ast.Import) else [(node.module or '').split('.')[0]] if isinstance(node,ast.ImportFrom) else []
            for target in targets:
                if target in local or target in modules:assert target in modules,target;pending.append(target)
    check('local import closure',True)
    with tempfile.TemporaryDirectory(prefix='b32-test261-author-') as td:
        folder=Path(td)
        for name,source in payload.items():(folder/name).write_text(source,encoding='utf-8')
        r=subprocess.run([sys.executable,'-m','unittest','-v','test_test199','test_b32_baseline_test'],cwd=folder,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
        (HERE/'AUTHOR_TEST_LOG.txt').write_text(r.stdout+r.stderr,encoding='utf-8')
        if r.returncode:print(r.stdout+r.stderr)
        check('CPU NumPy/mock suites',r.returncode==0)
    check('no Torch/scorer imported locally','torch' not in sys.modules and 'pycocoevalcap' not in sys.modules)
    report=dict(status='PASS',checks=checks,static_checks=len(checks),NumPy_mock_tests=13,neural_API_or_scorer_executed=False,
        author_test_log='AUTHOR_TEST_LOG.txt',source_version='ducanh2403/2-vi-cai-kia-qua-nhieu/261',
        checkpoint_SHA='18822f358b54b7807416edc245d9f4fffbcdfb47696bc3da4d7493662d1554be',
        actual_TEST_H5_read=False,CUDA_DDP_strictweights_Java_API='not run; user-run Kaggle checks required')
    (HERE/'CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',static_checks=len(checks),models_or_API_run=False)))

if __name__=='__main__':main()
