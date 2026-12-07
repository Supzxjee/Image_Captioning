"""Bind intact CE output by metadata/SHA before any model load; stdlib only."""
import hashlib,json,re,os,sys,math
from pathlib import Path

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def obtain(root,version,run,scratch,out,tokens,routing):
    if root:
        p=Path(root)
        if not p.is_dir():raise ValueError('Use the whole output folder, not an isolated weight file')
        return p
    if not re.fullmatch(r'[\w-]+/[\w-]+/[1-9][0-9]*',version):
        raise ValueError('Set exact owner/notebook/version, or attach whole output and set root; never latest')
    from kaggle_secrets import UserSecretsClient
    token=None
    for name in ('codex','KAGGLE_API_TOKEN'):
        try:value=UserSecretsClient().get_secret(name).strip()
        except Exception:continue
        if value:token=value;break
    if not token or token.startswith('sk-'):raise ValueError('Enable Kaggle Secret codex or KAGGLE_API_TOKEN; not an LLM key')
    tokens.append(token);cli=Path(scratch)/'source-cli'
    run([sys.executable,'-m','pip','install','-q','--target',cli,'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],600)
    env=os.environ.copy()
    for k in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):env.pop(k,None)
    env.update(PYTHONPATH=str(cli),KAGGLE_API_TOKEN=token,PYTHONUNBUFFERED='1')
    run([sys.executable,'-c','SOURCE_VERSION='+repr(version)+'\n'+routing],120,env)
    target=Path(out)/'input_source';target.mkdir()
    run([sys.executable,'-u','-c','from kaggle.cli import main; main()','kernels','output',version,'-p',target,'--file-pattern',r'(^|/)(best[.]bin|checkpoint[.]bin|.*[.](json|jsonl))$'],1800,env)
    return target

def bind(root,method,seed,source_hashes,complete):
    roots=[p.parent for p in Path(root).rglob('identity.json') if read(p).get('method')==method and read(p).get('seed')==seed]
    roots=[p for p in roots if not any(q in p.parents for q in roots)]
    if len(roots)!=1:raise ValueError('Need exactly one matching CE method/seed output')
    root=roots[0];identity=read(root/'identity.json');state=read(root/'progress.json');receipt=read(root/'source_receipt.json')
    expected=dict(method=method,seed=seed,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,sharing=False,sampler=f'image_grouped_{seed}_plus_epoch',test_used=False)
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('Wrong CE training recipe')
    if receipt['sha256']!=source_hashes or identity['source']!=receipt:raise ValueError('Wrong sealed training sources')
    latest=read(root/'checkpoint_receipt.json')
    if sha(root/'checkpoint.bin')!=latest['sha256']:raise ValueError('Damaged latest checkpoint')
    if latest['updates']!=state['updates']:raise ValueError('Cursor/receipt mismatch')
    if not complete:return dict(root=str(root),identity=identity,updates=state['updates'])
    if state['updates']!=177110 or state['epoch']!=11 or state['phase']!='train' or state['caption_events']!=5667470:raise ValueError('Need completed CE10 before SCST')
    history=state['history']
    if [r['epoch'] for r in history]!=list(range(1,11)):raise ValueError('Incomplete VALID history')
    if not all(math.isfinite(r['CIDEr']) for r in history):raise ValueError('Nonfinite VALID score')
    best=max(history,key=lambda x:x['CIDEr']);r=read(root/'best_receipt.json')
    if state['best_epoch']!=best['epoch'] or state['best_CIDEr']!=best['CIDEr'] or r['epoch']!=best['epoch'] or r['CIDEr']!=best['CIDEr'] or r.get('test_used') is not False:raise ValueError('Best must be first maximum VALID CIDEr')
    if sha(root/'best.bin')!=r['sha256']:raise ValueError('Damaged best checkpoint')
    return dict(root=str(root),checkpoint=str(root/'best.bin'),sha256=r['sha256'],epoch=r['epoch'],CIDEr=r['CIDEr'],identity=identity,history=history,source_sha256=source_hashes)
