import ast,json,hashlib,shutil
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def literals(s):
 d={}
 for n in ast.parse(s).body:
  if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
   try:d[n.targets[0].id]=ast.literal_eval(n.value)
   except (ValueError,TypeError):pass
 return d
def setval(s,k,v):
 n=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k);ls=s.splitlines(True)
 return ''.join(ls[:n.lineno-1])+k+'='+repr(v)+'\n'+''.join(ls[n.end_lineno:])
parent=R/'experiments/multiseed_completion/M2_CE_SEED44_RESUME_2GPU.ipynb';nb=json.loads(parent.read_bytes());s=''.join(nb['cells'][1]['source']);v=literals(s)
expected=json.loads((R/'.git/seed44_247_recovery/download/m2_only_bank_alignment_seed44_full10/source_receipt.json').read_text())['sha256']
assert v['SOURCE_SHA256']==expected
for k,val in [('SOURCE_VERSION','ducanh3/notebook7bc83c4c76/247'),('RUN_TAG','resume247'),('WALL_HOURS',6)]:s=setval(s,k,val)
transport=(P/'transport.py').read_text(encoding='utf-8');s+='\nTRANSPORT_SOURCE='+repr(transport)+'\nTRANSPORT_SHA256='+repr(hashlib.sha256(transport.encode()).hexdigest())+'\n'
body=''.join(nb['cells'][3]['source']);marker="    cfg['resume_root']=binding['root'];write_config()";assert body.count(marker)==1
body=body.replace(marker,"""    if hashlib.sha256(TRANSPORT_SOURCE.encode()).hexdigest()!=TRANSPORT_SHA256:raise ValueError('Changed resume transport')
    (OUTPUT/'resume_transport.py').write_text(TRANSPORT_SOURCE)
    transport={};exec(compile(TRANSPORT_SOURCE,'transport.py','exec'),transport)
    binding['root']=str(transport['stage'](binding['root'],SOURCE,OUTPUT))
    cfg['resume_root']=binding['root'];write_config()""")
nb['cells'][0]['source']='''# M2 CE seed44 · tiếp tục v247 đến đủ10epoch

T4x2, InternetON. Gắn ducanh2403/visual-cache, vuthetam/mscoco-2014 vàducanh2403/csa-semantic-banks-v130. Bật Secretcodex/KAGGLE_API_TOKEN cóquyền đọcducanh3/notebook7bc83c4c76/247. SOURCE_VERSIONđãđiền. HoặcmounttoànbộOutputv247 vàđiềnRESUME_ROOT.

ĐúnglatestcheckpointSHA13547520… tại164500update/epoch10/batch5101, còn12610updates. Giữoptimizer/RNG/lịchCE10 vàpayloadtrain. Logđuôisaucheckpointđượcgiữbảnsao; phầnlogdùngresumechỉđượcchấpnhậnnếuSHAkhớpreceipt. Khôngtrainlạitừđầu,khôngTEST/RR.

Cap6h gồmsetup/traincònlại/VALIDscorers, khôngETA. GiữtoànbộOutput. Gửi m2_only_bank_alignment_seed44_resume247_review.zip vàSaveVersionmới. Static/mockđãkiểm,chưachạyTorch/model/GPUtrênhost.
'''.splitlines(True)
nb['cells'][1]['source']=s.splitlines(True);nb['cells'][3]['source']=body.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE_SEED44_RESUME_V247_API_2GPU.ipynb';(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),payload_sha256=expected,transport_sha256=hashlib.sha256(transport.encode()).hexdigest(),source_version='ducanh3/notebook7bc83c4c76/247',model_executed=False),indent=2));print(name,len(raw))
