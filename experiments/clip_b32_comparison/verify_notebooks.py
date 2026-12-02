"""Static recipe comparisons + NumPy/mock subprocesses; no Torch/model runs."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from make_notebooks import build,ROOT,HERE,BASE,FULL


def digest(x):return hashlib.sha256(x.encode()).hexdigest()


def main():
    checks=[];results={}
    def check(name,ok):
        checks.append(dict(check=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    products={}
    for arm in ('baseline','full'):
        nb,p,before=build(arm,version='V3');products[arm]=p
        cells=[''.join(c['source']) for c in nb['cells']]
        for i,c in enumerate(nb['cells']):
            if c['cell_type']=='code':compile(cells[i],f'{arm}_cell{i}','exec')
        for name,code in p.items():
            if name.endswith('.py'):ast.parse(code,filename=name)
        check(arm+' source/cells compile',True)
        runner=p['run_csa_full.py'];old=before['run_csa_full.py']
        start="        while state['epoch']<=10:"
        end='    finally:\n        accelerator.end_training()'
        loop=lambda x:x[x.index(start):x.index(end,x.index(start))]
        check(arm+' entire main CE/VALID loop unchanged',loop(runner)==loop(old))
        for name in ('bank_layers.py','semantic_patch_model.py','patch_beam.py','score_full.py','csa_full_data.py'):
            check(arm+' unchanged '+name,p[name]==before[name])
        # These data functions define exposure/CE ordering and LR independently of cache I/O.
        def fns(x,names):
            return {n.name:ast.dump(n,include_attributes=False) for n in ast.parse(x).body if isinstance(n,ast.FunctionDef) and n.name in names}
        names={'encode_tokens','learning_rate','validate_state','load_stage'}
        check(arm+' original LR/encoding/cursor/stage-validation unchanged',fns(p['full_data.py'],names)==fns(before['full_data.py'],names))
        names={'fixed_banks','checked_inputs','checked_root'}
        check(arm+' exact B16 text/cache checks unchanged',fns(p['semantic_data.py'],names)==fns(before['semantic_data.py'],names))
        check(arm+' original Adam and DDP precision',all(x in runner for x in ["mixed_precision='no'","gradient_accumulation_steps=1","betas=(.9,.99),eps=1e-8,weight_decay=0","lr=8e-6","torch.backends.cuda.matmul.allow_tf32=False"]))
        check(arm+' original sampler/dropout RNG',all(x in runner for x in ['order_for_epoch(data,epoch,seed)','torch.manual_seed(seed*101+rank)','np.random.seed(seed+rank)']))
        check(arm+' periodic checkpoint and strict resume',all(x in runner for x in ["state['updates']%500==0","ck['identity']!=identity","optimizer.load_state_dict","rng_by_rank"]))
        check(arm+' model49/pack98',all(x in p['csa_patch_model.py'] for x in ['(49, 768)','(98, 512)','memory.split(49, dim=1)']))
        check(arm+' exact corrected Train/VALID paths prefilled',all(x in cells[1] for x in ['/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/train_visual_features.h5','/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/val_visual_features.h5']))
        active_setup=cells[1].split('SOURCE_PAYLOADS =',1)[0]
        check(arm+' TEST file not configured','clip-test-features-mscoco-2014' not in active_setup and 'test_visual_features.h5' not in active_setup)
        check(arm+' no visual copy or new backend',"feature_storage='" not in cells[1] and 'torch.compile(' not in cells[1]+cells[3] and 'SEED=42' in cells[1])
        check(arm+' protocol separates CE-only scope',all(x in cells[3] for x in ['test_used=False,SCST=False,reranking=False','--nproc_per_node=2','--max_restarts=0']))
        check(arm+' pretrained checkpoints not downloaded','kernels output' not in ''.join(cells) and 'kaggle.api' not in ''.join(cells))
        with tempfile.TemporaryDirectory(prefix='b32-static-') as td:
            folder=Path(td)
            for name,code in p.items():(folder/name).write_text(code,encoding='utf-8')
            r=subprocess.run([sys.executable,'-m','unittest','-v','test_b32_data','test_semantic_data','test_csa_full_data','test_gradient_agreement'],cwd=folder,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
            (HERE/f'{arm.upper()}_V3_AUTHOR_CHECK_LOG.txt').write_text(r.stdout+r.stderr,encoding='utf-8')
            check(arm+' NumPy/mock test suite',r.returncode==0)
            results[arm]=dict(tests=21,status='PASS',model_executed=False,log=f'{arm.upper()}_V3_AUTHOR_CHECK_LOG.txt')
        # Cells carry exact source hashes; keep the notebook disconnected from mutable repo HEAD.
        vals={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(cells[1]).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='SOURCE_SHA256'}
        check(arm+' all embedded SHA256 match',vals['SOURCE_SHA256']=={n:digest(c) for n,c in p.items()})
    for name in ['b32_data.py','full_data.py','csa_patch_model.py','visual_only_model.py','semantic_data.py','bank_layers.py','patch_beam.py']:
        check('Same shared source across arms '+name,products['baseline'][name]==products['full'][name])
    check('Baseline semantic disabled',"semantic=False," in ''.join(json.loads((HERE/'B32_BASELINE_MATCHED_XE10_2GPU_V3.ipynb').read_text(encoding='utf-8'))['cells'][1]['source']))
    check('Full semantic enabled',"semantic=True," in ''.join(json.loads((HERE/'B32_FULL_MATCHED_XE10_2GPU_V3.ipynb').read_text(encoding='utf-8'))['cells'][1]['source']))
    check('No local neural library imported','torch' not in sys.modules)
    report=dict(date='2026-12-02',status='PASS',checks_count=len(checks),checks=checks,test_suites=results,
        actual_H5_headers_verified=False,CUDA_model_DDP_executed=False,local_checks_only='AST/source equality/NumPy/mock H5; user-run actual cache and GPU preflight remain required',
        baseline_trainable_parameters_expected=29553424,full_trainable_parameters_expected=53183736,
        recipe=dict(epochs=10,seed=42,batch=32,updates=177110,precision='FP32',decoder_layers=3,dropout=.2,feature_sharing=False),
        parent_notebooks={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [BASE,FULL]})
    (HERE/'AUTHOR_CHECKS_V3.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',static_checks=len(checks),NumPy_mock_tests=42,models_executed=False)))


if __name__=='__main__':main()
