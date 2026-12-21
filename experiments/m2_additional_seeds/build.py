import ast,json,hashlib,copy,shutil,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1];D=Path.home()/'Downloads'
def literals(s):
 out={}
 for n in ast.parse(s).body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
   try:out[n.targets[0].id]=ast.literal_eval(n.value)
   except (ValueError,TypeError):pass
 return out
def replace_literal(s,key,value):
 n=next(x for x in ast.parse(s).body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==key)
 lines=s.splitlines(True)
 return ''.join(lines[:n.lineno-1])+key+' = '+repr(value)+'\n'+''.join(lines[n.end_lineno:])
manifest={}
for seed in [44,45]:
 for mode in ['RUN1','RESUME']:
  parent=R/'experiments/multiseed_completion'/f'M2_CE_SEED44_{mode}_2GPU.ipynb'
  nb=json.loads(parent.read_bytes());setup=''.join(nb['cells'][1]['source']);old=literals(setup);payload=copy.deepcopy(old['SOURCE_PAYLOADS'])
  for name,s in payload.items():assert hashlib.sha256(s.encode()).hexdigest()==old['SOURCE_SHA256'][name]
  if seed==45:
   target="cfg.get('seed') not in (42,43,44)";assert payload['csa_full_runtime.py'].count(target)==1
   payload['csa_full_runtime.py']=payload['csa_full_runtime.py'].replace(target,"cfg.get('seed') not in (42,43,44,45)")
  for key,value in [('SEED',seed),('SOURCE_PAYLOADS',payload),('SOURCE_SHA256',{n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})]:setup=replace_literal(setup,key,value)
  nb['cells'][1]['source']=setup.splitlines(True)
  nb['cells'][0]['source']=f'''# M2 CE seed {seed} · {mode}

CLIPB16 + learned aggregation M1/M2 hiện tại, decoderparallel3/dropout0.2, FP32/globalbatch32, CE10, Accelerate2GPU, đọcH5trực tiếp. Chọn best=maxVALIDCIDEr. Khảo sát truy hồi đang tách riêng, chưa thay aggregation.

Kaggle T4×2, Internet ON. Gắn ducanh2403/visual-cache, vuthetam/mscoco-2014, ducanh2403/csa-semantic-banks-v130. RUN1 không cần Secret. RESUME điền SOURCE_VERSION=owner/notebook/version và bật Secretcodex/KAGGLE_API_TOKEN hoặc gắn toàn bộOutput cũ rồi điền RESUME_ROOT. Phải cùngseed/method/sourcehash.

RUN1 cap10.5h, RESUME cap8h, làgiới hạnphiên, khôngETA. M2CE10 thường cần resume, giữ toàn bộOutput/best.bin/checkpoint.bin/receipts/identity/evaluations/logs. Tiếp tục bằng notebookRESUME, giữ optimizer/RNG/cursor và lịch10epoch. Chưa chấmTEST hayrerank trong lượtCE. Static/mockPASS không phải GPU/modelPASS.
'''.splitlines(True)
  for i,c in enumerate(nb['cells']):
   if c['cell_type']=='code':
    c['outputs']=[];c['execution_count']=None
    for sep in ['','\n']:compile(sep.join(c['source']),f'{seed}/{mode}/{i}','exec')
  for name,s in payload.items():
   if name.endswith('.py'):compile(s,name,'exec')
  raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
  name=f'M2_CE_SEED{seed}_{mode}_2GPU.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,D/name)
  manifest[name]=dict(seed=seed,mode=mode,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),parent=str(parent.relative_to(R)),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),payload_sha256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in payload.items()})
(P/'BUILD.json').write_text(json.dumps(manifest,indent=2))
with zipfile.ZipFile(D/'M2_CE_THEM_SEED44_45.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in manifest:z.write(P/name,name)
 z.write(P/'GUIDE.md','HUONG_DAN.md')
print({name:value['bytes'] for name,value in manifest.items()})
