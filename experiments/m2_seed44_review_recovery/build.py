import json,hashlib,shutil,ast
from pathlib import Path
P=Path(__file__).resolve().parent
parent=P.parents[1]/'experiments/m2_seed43_test_rerank/M2_CE43_V232_TEST5000_RERANK_2GPU.ipynb'
nb0=json.loads(parent.read_bytes());source=''.join(nb0['cells'][3]['source']);routing=ast.literal_eval(next(n.value for n in ast.parse(source).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='ROUTING_PREFLIGHT'))
code='''import os,sys,json,subprocess,tempfile,zipfile,hashlib,traceback
from pathlib import Path
SOURCE_VERSION='ducanh3/notebook7bc83c4c76/247'
OUT=Path('/kaggle/working/m2_seed44_v247_review_recovery')
if OUT.exists():raise RuntimeError('Preserve prior recovery Output, use a fresh CPU session')
OUT.mkdir();CLI=Path(tempfile.mkdtemp(prefix='kaggle-review-cli-'))
complete=False;secret=None
try:
    subprocess.run([sys.executable,'-m','pip','install','-q','--target',str(CLI),'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],check=True,timeout=900)
    from kaggle_secrets import UserSecretsClient
    for name in ('codex','KAGGLE_API_TOKEN'):
        try:value=UserSecretsClient().get_secret(name).strip()
        except Exception:continue
        if value:secret=value;break
    if not secret or secret.startswith('sk-'):raise RuntimeError('Enable Kaggle Secret codex or KAGGLE_API_TOKEN with access to v247')
    env=os.environ.copy()
    for key in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):env.pop(key,None)
    env.update(PYTHONPATH=str(CLI),KAGGLE_API_TOKEN=secret,PYTHONUNBUFFERED='1')
    subprocess.run([sys.executable,'-c','SOURCE_VERSION='+repr(SOURCE_VERSION)+'\\n'+ROUTING],env=env,check=True,timeout=180)
    target=OUT/'download';target.mkdir()
    args=[sys.executable,'-u','-c','from kaggle.cli import main; main()','kernels','output',SOURCE_VERSION,'-p',str(target),'--file-pattern',r'(^|/).*[.](json|jsonl|log|txt|py|md)$']
    subprocess.run(args,env=env,check=True,timeout=2400)
    identities=[]
    for p in target.rglob('identity.json'):
        i=json.loads(p.read_text());root=p.parent
        record=dict(path=str(p.relative_to(target)),seed=i.get('seed'),method=i.get('method'))
        for name in ('progress.json','best_receipt.json','checkpoint_receipt.json','run_status.json'):
            if (root/name).is_file():
                d=json.loads((root/name).read_text());record[name]={k:d.get(k) for k in ['epoch','phase','updates','caption_events','best_epoch','best_CIDEr','complete','sha256','CIDEr'] if k in d}
        identities.append(record)
    files=[dict(path=str(p.relative_to(OUT)),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in target.rglob('*') if p.is_file()]
    complete=bool(files)
    (OUT/'inventory.json').write_text(json.dumps(dict(source=SOURCE_VERSION,files=files,identities=identities,training=False,weights_downloaded=False),indent=2))
    print(json.dumps(identities,indent=2),flush=True)
except BaseException:
    text=traceback.format_exc()
    if secret:text=text.replace(secret,'[REDACTED]')
    (OUT/'failure.txt').write_text(text);print(text,flush=True)
finally:
    (OUT/'run_status.json').write_text(json.dumps(dict(complete=complete,source=SOURCE_VERSION,training=False,models_loaded=False)))
    archive=OUT.with_name(OUT.name+'_review.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUT.rglob('*'):
            if p.is_file():z.write(p,str(p.relative_to(OUT)))
    print('SEND REVIEW',archive,flush=True)
'''
code='ROUTING='+repr(routing)+'\n'+code
compile(code,'recovery','exec')
header='''# Lấy lại review seed44 từ v247 bằng CPU

Kaggle AcceleratorNone(CPU), InternetON. Bật Secretcodex hoặcKAGGLE_API_TOKEN cóquyềnđọc ducanh3/notebook7bc83c4c76/247. KhôngcầngắnDataset. Tải metadata/log/source củađúngSaveVersion, không tải trọng số, khôngtrain/nạpmôhình. GiữOutputv247hiệntại.

Gửi m2_seed44_v247_review_recovery_review.zip. Nếuv247khôngcólưuOutput, notebookghi inventory/lỗi, khôngkhôiphụcđượcfile /tmpđãmất. Cần xemmetadata trướcquyếtđịnhtiếptheo. Kiểmtratĩnhđãqua, APIruntimechưachạytrêntàikhoảnuser.
'''
cells=[dict(cell_type='markdown',metadata={},source=header.splitlines(True)),dict(cell_type='code',metadata={},source=code.splitlines(True),execution_count=None,outputs=[])]
for sep in ['', '\n']:compile(sep.join(cells[1]['source']),'cell','exec')
nb=dict(nbformat=4,nbformat_minor=5,metadata=nb0['metadata'],cells=cells)
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();name='M2_SEED44_V247_REVIEW_RECOVERY_CPU.ipynb'
(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'CHECKS.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),syntax_two_readers=True,metadata_filter=True,exact_source='ducanh3/notebook7bc83c4c76/247',weights_downloaded=False,models_executed=False,local_access_failed='HTTPError'),indent=2));print(name,len(raw))
