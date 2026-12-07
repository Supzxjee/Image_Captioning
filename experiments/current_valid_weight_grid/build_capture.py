"""Build CPU/static only; GPU and checkpoint loads are user-run."""
import ast,gzip,hashlib,json,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1];sys.path.insert(0,str(ROOT))
from experiments.clip_patch_baseline.make_seed_rerank_notebooks import embedded
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def assets():
    parent=ROOT/'experiments/beam_scst_epoch2/run1_review_cache/source/test'
    common={str(p.relative_to(parent)).replace('\\','/'):p.read_text(encoding='utf-8') for p in parent.rglob('*') if p.is_file() and p.suffix in ('.py','.json')}
    common['FULL_PROMPT_FRESH_V175_RESULT.json']=(ROOT/'experiments/csa_paper/FULL_PROMPT_FRESH_V175_RESULT.json').read_text(encoding='utf-8')
    common['valid_override.py']=(HERE/'valid_override.py').read_text(encoding='utf-8')
    common['package_valid.py']=(HERE/'package_valid.py').read_text(encoding='utf-8')
    n=read(ROOT/'experiments/clip_patch_baseline/CSA_PER_CAPTION_SEED43_RERANK_TEST5000_API_2GPU.ipynb')
    ce=embedded(''.join(n['cells'][3]['source']),'csa_per_caption_test_data.py')
    branches={}
    for name,data in [('CE43',ce),('SCST2_43',common['csa_per_caption_test_data.py'])]:
        src=dict(common)
        src['csa_per_caption_test_data.py']=data+'\n'+common['valid_override.py']
        runner=src['run_csa_per_caption_test.py'];needle='    return module\n'
        assert runner.count(needle)==1
        runner=runner.replace(needle,"    if cfg.get('semantic'):module.configure_valid(cfg)\n"+needle)
        src['run_csa_per_caption_test.py']=runner
        rerank=src['csa_per_caption_rerank_data.py'];needle="r['split'] == 'test'"
        assert rerank.count(needle)==1
        rerank=rerank.replace(needle,"r['split'] == 'val'")
        old="if sha(test/'test_references.json')!='311ff29fc3dab1dde650a01b141c2498fbc44a4d7f96f63059dfffe0bdd6e776':raise ValueError('TEST references differ from same-seed CE')"
        assert rerank.count(old)==1
        src['csa_per_caption_rerank_data.py']=rerank.replace(old,"if sha(test/'test_references.json')!=read(HERE/'REPLAY_RECEIPTS.json')['reference_sha256']:raise ValueError('Changed VALID references')")
        for path,code in src.items():
            if path.endswith('.py'):ast.parse(code,filename=path)
        branches[name]=src
    raw=json.dumps(branches,ensure_ascii=False,separators=(',',':')).encode();packed=gzip.compress(raw,mtime=0)
    (HERE/'capture_sources.json.gz').write_bytes(packed)
    save(HERE/'CAPTURE_ASSETS.json',dict(compressed_sha256=hashlib.sha256(packed).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),bytes=len(packed),files_per_stage={s:len(d) for s,d in branches.items()},sources_sha256={s:{n:hashlib.sha256(v.encode()).hexdigest() for n,v in d.items()} for s,d in branches.items()},models_run=False))
    print('Sources packaged/static parse PASS',len(packed))

def build(commit):
    m=read(HERE/'CAPTURE_ASSETS.json')
    previous=read(ROOT/'experiments/rerank_component_ablation/RERANK_SEVEN_POLICIES_CE179_SCST202_CPU.ipynb')
    setup='''import gzip,hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,urllib.request,shutil
from pathlib import Path
VISUAL_CACHE=Path('/kaggle/input/datasets/ducanh2403/visual-cache')
COCO_JSON=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
PROMPT_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-prompt-full-karpathy-v175')
DETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')
SECRET_NAMES=('codex','KAGGLE_API_TOKEN')
WALL_HOURS=4 # stop cap for inference only, not ETA or GPU billing
OUTPUT=Path('/kaggle/working/current_valid179_202_capture')
for p in (VISUAL_CACHE,COCO_JSON,PROMPT_ROOT,DETECTIONS):
    if not p.exists():raise FileNotFoundError('Attach/correct input: '+str(p))
if OUTPUT.exists():raise RuntimeError('Preserve output; use fresh session')
OUTPUT.mkdir();SOURCE=Path(tempfile.mkdtemp(prefix='current-valid-',dir='/tmp'));DEPS=SOURCE/'deps';CLI=SOURCE/'cli'
DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1')
'''
    setup+=f"SNAPSHOT_URL='https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/current_valid_weight_grid/capture_sources.json.gz'\nSNAPSHOT_COMPRESSED_BYTES={m['bytes']}\nCOMPRESSED_SHA256={m['compressed_sha256']!r}\nSNAPSHOT_SHA256={m['raw_sha256']!r}\n"
    helper=''.join(previous['cells'][2]['source'])
    execution='''complete=False;tokens=[]
try:
    sources=json.loads(fetch_snapshot())
    for stage,files in sources.items():
        src=SOURCE/stage;src.mkdir()
        for name,code in files.items():
            relative=Path(name)
            if relative.is_absolute() or '..' in relative.parts:raise ValueError('Unsafe source path')
            p=src/relative;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(code,encoding='utf-8')
    # Runtime guard precedes checkpoint download. No Torch reinstall.
    run([sys.executable,'-u',SOURCE/'CE43/cuda_runtime_guard.py','--output',OUTPUT],90)
    run([sys.executable,'-m','pip','install','-q','--target',CLI,'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2'],600)
    from kaggle_secrets import UserSecretsClient
    token=''
    for name in SECRET_NAMES:
        try:token=UserSecretsClient().get_secret(name).strip()
        except Exception:continue
        if token:break
    if not token:raise RuntimeError('Enable codex or KAGGLE_API_TOKEN secret')
    # Token is inherited only by the API subprocess; it is never printed or stored.
    download_api=SOURCE/'download_api.py'
    download_api.write_text("import os,sys;from kaggle.cli import main;main()")
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    plan=[('CE43','ducanh3/notebook7bc83c4c76/179','best.bin','a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'),('SCST2_43','ducanh3/notebook7bc83c4c76/202','pilot_checkpoint.bin','5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb')]
    for stage,version,filename,expected in plan:
        src=SOURCE/stage;out=OUTPUT/stage;out.mkdir();weights=src/'weights';weights.mkdir()
        os.environ['PYTHONPATH']=str(CLI)
        old_token=os.environ.get('KAGGLE_API_TOKEN');os.environ['KAGGLE_API_TOKEN']=token
        try:run([sys.executable,download_api,'kernels','output',version,'-p',weights,'--file-pattern','(^|/)'+filename.replace('.','[.]')+'$'],1800)
        finally:
            if old_token is None:os.environ.pop('KAGGLE_API_TOKEN',None)
            else:os.environ['KAGGLE_API_TOKEN']=old_token
        candidates=[p for p in weights.rglob(filename) if hashlib.sha256(p.read_bytes()).hexdigest()==expected]
        if len(candidates)!=1:raise ValueError('Missing/ambiguous exact checkpoint '+version)
        cfg=dict(semantic=True,output=str(out),stage=str(src/'patches'),dataset_json=str(COCO_JSON),visual_cache=str(VISUAL_CACHE),prompt_test_root=str(PROMPT_ROOT),checkpoint_root=str(candidates[0]),worker_seconds=2400)
        config=src/'config.json';config.write_text(json.dumps(cfg,indent=2));os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(src)
        (out/'checkpoint_source.json').write_text(json.dumps(dict(version=version,sha256=expected,filename=filename)))
        script=src/'run_csa_per_caption_test.py'
        for mode,cap in [('checkpoint_preflight',180),('prepare',1800)]:run([sys.executable,'-u',script,mode,'--config',config],cap)
        run([*launch,script,'worker','--config',config],2450)
        # Bind rerank verification to these newly saved VALID top1 files, not old TEST receipts.
        hashes=[hashlib.sha256((out/f'captions_rank{r}.json').read_bytes()).hexdigest() for r in (0,1)]
        (src/'REPLAY_RECEIPTS.json').write_text(json.dumps(dict(checkpoint_sha256=expected,rank_caption_sha256=hashes,reference_sha256=hashlib.sha256((out/'test_references.json').read_bytes()).hexdigest())))
        rerank=out/'rerank';rerank.mkdir()
        rc=dict(output=str(rerank),test_output=str(out),dataset_json=str(COCO_JSON),detections=str(DETECTIONS),model_cache=str(SOURCE/'hf_cache'),phase_seconds=2400)
        rcpath=src/'rerank_config.json';rcpath.write_text(json.dumps(rc))
        run([sys.executable,'-u',src/'csa_per_caption_rerank_data.py',rcpath],900)
        runner=src/'run_csa_per_caption_rerank.py'
        for mode,cap in [('prefetch',1200),('text_preflight',300)]:run([sys.executable,'-u',runner,mode,rcpath],cap)
        run([*launch,runner,'worker',rcpath],2450)
    os.environ['PYTHONPATH']=str(SOURCE/'CE43')
    run([sys.executable,'-u',SOURCE/'CE43/package_valid.py',OUTPUT],300)
    (OUTPUT/'capture_sources_sha.json').write_text(json.dumps(dict(url=SNAPSHOT_URL,raw_sha256=SNAPSHOT_SHA256),indent=2))
    complete=True
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,training=False,test_decoding=False,official_scoring=False)))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.txt','.log','.gz'):z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW:',review,flush=True)
    print('Preserve VALID_CANDIDATES.json.gz for CPU sweep; no automatic retry.',flush=True)
'''
    header='# VALID capture: CE179 và SCST202, không train\n\nT4×2, Internet ON, Secret codex/KAGGLE_API_TOKEN có quyền đọc179/202. Gắn visual-cache, mscoco-2014 (cảJPEG), prompt-full-karpathy-v175 và objectdetectionecache; sửa PROMPT_ROOT theo đường dẫn thật. Chỉ sinh5beam/VALID5000 và CLIP/O; không TEST decode hoặc scorer. Giữ entireOutput; gửi reviewZIP và số SaveVersion để khóa notebook CPU quét66bộ. Cap4h là giới hạn, không ETA.\n'
    nb=dict(nbformat=4,nbformat_minor=5,metadata=previous['metadata'],cells=[])
    for i,(kind,text) in enumerate([('markdown',header),('code',setup),('code',helper),('code',execution)]):
        c=dict(cell_type=kind,id='valid-capture-'+str(i),metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,'cell'+str(i),'exec');c.update(outputs=[],execution_count=None)
        nb['cells'].append(c)
    target=HERE/'VALID179_202_CAPTURE_2GPU.ipynb';save(target,nb);assert target.stat().st_size<1_000_000
    shutil.copy2(target,Path('C:/Users/leduc/Downloads')/target.name)
    save(HERE/'CAPTURE_BUILD.json',dict(commit=commit,notebook_sha256=sha(target),bytes=target.stat().st_size,models_run=False,Kaggle_run=False))
    print('Notebook built',target.stat().st_size)

if __name__=='__main__':assets() if len(sys.argv)==1 else build(sys.argv[1])
