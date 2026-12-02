"""Static, import-closure and NumPy-only checks. NEVER imports Torch/neural modules."""
import ast
import builtins
import hashlib
import json
from pathlib import Path
import subprocess
import symtable
import sys
import tempfile
from make_notebooks import build,HERE,METHOD,STATUS

def main():
    src,before=build();checks=[]
    def check(name,ok):
        checks.append(dict(check=name,passed=bool(ok)))
        if not ok:raise AssertionError(name)
    def sha(s):return hashlib.sha256(s.encode()).hexdigest()
    changed=['run_csa_full.py','csa_full_runtime.py','score_csa_full.py']
    check('Only runner/factory/preflight/result annotation change in sealed parent',sorted(n for n in before if src[n]!=before[n])==sorted(changed))
    for n in ('bank_layers.py','csa_patch_model.py','semantic_patch_model.py','full_data.py','csa_full_data.py','semantic_data.py','patch_data.py','patch_beam.py','score_full.py','cuda_runtime_guard.py'):
        check('Exact B16 parent '+n,src[n]==before[n])
    for n,c in src.items():
        if n.endswith('.py'):compile(c,n,'exec')
    check('All embedded Python sources compile',True)
    check('RCA class adds no constructor/parameters/modules','def __init__' not in src['rca_model.py'] and 'nn.Linear' not in src['rca_model.py'])
    check('Same M3 shared partitions and temperature',all(x in src['rca_model.py'] for x in ('weight[:,512:1024]','weight[:,:512]','(sn-sp)/.1','super().forward','super().streams')))
    check('Candidate inactive values masked before projections',src['rca_model.py'].index('masked_fill')<src['rca_model.py'].index('F.linear'))
    check('No duplicate encode in joint forward',src['rca_model.py'].count('self.core.encode(')==1)
    runner=src['run_csa_full.py']
    check('RCA uses same DDP forward',all(x in runner for x in ['predict(wrapped,x,seq[:,:-1],ev,rca=True)','return_rca=True','aux_stats[1]','dist.all_reduce(aux_stats)']) and '.module' not in runner)
    check('Joint objective keeps CE token normalization',"loss=nll*(2/int(count[0]))" in runner and "aux*(2/max(float(aux_stats[1]),1e-12))" in runner)
    check('Recipe kept FP32/Adam/DDP/exposure/sampler',all(x in runner for x in ["mixed_precision='no'","gradient_accumulation_steps=1","betas=(.9,.99),eps=1e-8,weight_decay=0","order_for_epoch(data,epoch,seed)","state['epoch']<=10"]))
    check('Resume locks RCA method/hyperparameters/cache',all(x in runner for x in [METHOD,"rca_lambda=cfg['rca_lambda']","rca_pair_cache=stage['rca']","ck['identity']!=identity","state['updates']%500==0"]))
    def function_text(code,name):
        tree=ast.parse(code);node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
        return ast.dump(node,include_attributes=False)
    check('Entire validation function unchanged',function_text(runner,'validate')==function_text(before['run_csa_full.py'],'validate'))
    check('Validation uses label-free semantic context',"else context.events(data,events,device)" in runner and 'return super().forward' in src['rca_model.py'])
    check('Teacher reads only TRAIN CLS rows',all(x in src['rca_pairs.py'] for x in ["data['locations'][:TRAIN_IMAGES]","f['features'][rows,0,:]","data['ids'][:TRAIN_IMAGES]","row['group']!='train'","indices>=TRAIN_IMAGES"]))
    check('Official artifact SHA and safe weight loading',"weights_only=True" in src['rca_pairs.py'] and "sha(weights)!=WEIGHTS_SHA" in src['rca_pairs.py'])
    check('No encoder/tokenizer/model loading','from_pretrained' not in src['rca_pairs.py'])
    check('TRAIN annotations filtered before accumulation','if identity not in wanted:continue' in src['rca_annotations.py'])
    check('Joint first32 and tail27 guard + full exact inference',all(x in src['rca_guard.py'] for x in ['first32','tail27','ref_grads','rtol=0,atol=0','torch.autograd.grad','53183736']))
    check('Cache pins producer and TRAIN-only candidate vocabulary',all(x in src['rca_pairs.py'] for x in ["m.get('producer_sha256')",'if t in train_text_ids','candidate_train_text_ids']))
    # Catch misspelled globals in each module without importing any neural dependency.
    failures=[]
    for name,code in src.items():
        if not name.endswith('.py'):continue
        table=symtable.symtable(code,name,'exec');bound={s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported() or s.is_namespace()}
        bound|=set(dir(builtins))|{'__name__','__file__','__package__'}
        def walk(t):
            for symbol in t.get_symbols():
                if symbol.is_referenced() and symbol.is_global() and symbol.get_name() not in bound:failures.append((name,symbol.get_name()))
            for child in t.get_children():walk(child)
        walk(table)
    check('All embedded sources have no unresolved globals',not failures)
    local_modules={Path(n).stem for n in src if n.endswith('.py')}
    external={'argparse','ast','base64','bisect','collections','concurrent','contextlib','copy','csv','dataclasses','datetime','functools','glob','hashlib','heapq','importlib','io','itertools','json','math','multiprocessing','os','pathlib','pickle','queue','random','re','shutil','signal','statistics','subprocess','sys','tarfile','tempfile','threading','time','traceback','types','typing','unicodedata','unittest','urllib','warnings','zipfile','numpy','torch','accelerate','h5py','pycocoevalcap','nltk','ijson'}
    imports=[]
    for name,code in src.items():
        if not name.endswith('.py') or name=='make_full_notebook.py':continue # Inherited authoring-only text, AST tested, never runtime imported.
        for n in ast.walk(ast.parse(code)):
            names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module] if isinstance(n,ast.ImportFrom) and n.module else []
            for item in names:
                module=item.split('.')[0]
                if module not in external|local_modules:imports.append((name,module))
    check('Self-contained import closure '+repr(imports),not imports)
    for path in HERE.glob('*.ipynb'):
        nb=json.loads(path.read_text(encoding='utf-8'));cells=[''.join(c['source']) for c in nb['cells']]
        for c,cell in zip(cells,nb['cells']):
            if cell['cell_type']=='code':compile(c,path.name,'exec')
        literals={n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(cells[1]).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SOURCE_PAYLOADS','SOURCE_SHA256')}
        check(path.name+' embedded seals',literals['SOURCE_SHA256']=={n:sha(c) for n,c in literals['SOURCE_PAYLOADS'].items()})
        setup=cells[1].split('SOURCE_PAYLOADS =')[0]
        cfg_node=next(n.value for n in ast.parse(setup).body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='cfg' for t in n.targets))
        env={k:Path('/mock')/k for k in ('OUTPUT','SOURCE','COCO_JSON','VISUAL_CACHE','CHAIR','BANK_ROOT','PROMPT_ROOT')}
        env.update(SEED=42,RESUME_ROOT='',RCA_CACHE_ROOT='')
        cfg=eval(compile(ast.Expression(cfg_node),'<config-expression>','eval'),{'dict':dict,'str':str},env)
        check(path.name+' complete configuration',cfg['method']==METHOD and cfg['seed']==42 and cfg['rca_lambda']==.05 and cfg['csa_per_caption_full'] and cfg['resume_root']=='')
        check(path.name+' visualB16 fresh42',"/ducanh2403/visual-cache" in setup and 'SEED=42' in setup and "RESUME_ROOT=''" in setup and 'b32' not in setup.lower())
        check(path.name+' no TEST configured','test_visual_features' not in setup)
        if path.name.startswith('FULL_'):
            check('Train labels cache required; no CPU build on GPU','SOURCE/\'rca_pairs.py\'' not in cells[3] and "RCA_CACHE_ROOT=''" in setup)
            check('Quota15h bounded active cap14h','WALL_HOURS=14' in setup)
            check('Full status and no RL/rerank',STATUS in cells[3] and 'test_used=False,SCST=False,reranking=False' in cells[3])
        else:
            check('CPU only workflow no CUDA/optimizer/model calls','cuda_runtime_guard' not in cells[3] and "'worker'" not in cells[3] and "'preflight'" not in cells[3] and "semantic=False" in setup)
    with tempfile.TemporaryDirectory(prefix='rca-author-') as td:
        folder=Path(td)
        for name,code in src.items():(folder/name).write_text(code,encoding='utf-8')
        p=subprocess.run([sys.executable,'-m','unittest','-v','test_rca_pairs','test_full_data','test_local_stage','test_semantic_data','test_csa_full_data','test_gradient_agreement'],cwd=folder,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=120)
        (HERE/'AUTHOR_CHECK_LOG.txt').write_text(p.stdout+p.stderr,encoding='utf-8')
        check('New RCA and inherited NumPy/mock tests',p.returncode==0)
    check('No local Torch imported','torch' not in sys.modules)
    report=dict(status='PASS',date='2026-12-02',checks=checks,models_executed=False,CUDA_model_DDP_verified=False,actual_cache_examined=False,limitations='AST/NumPy/mock only. User-run CPU pairing and CUDA/DDP guards still pending.')
    (HERE/'AUTHOR_CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(status='PASS',static_checks=len(checks),models_executed=False)))

if __name__=='__main__':main()
