"""Build evaluation-only recovery; never execute the notebook or model here."""
from pathlib import Path
import ast,hashlib,json,re
P=Path(__file__).resolve().parent
C=P/'baseline43_scst_run3_cache'
original=json.loads((P/'BASELINE_CE43_V3_BEAM_SCST2_VALID_TEST_2GPU.ipynb').read_bytes())
cell1=''.join(original['cells'][1]['source'])
tree=ast.parse(cell1)
values={n.targets[0].id:ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ['SOURCE_PAYLOADS','SOURCE_SHA256']}
payload=values['SOURCE_PAYLOADS'];training_sha=values['SOURCE_SHA256']
assert training_sha==json.loads((C/'source_receipt.json').read_bytes())['sha256']
assert all(hashlib.sha256(v.encode()).hexdigest()==training_sha[k] for k,v in payload.items())
old="if training!='2.11.0+cu128' or current not in ('2.11.0+cu128','2.11.0+cu130'):"
new="if not ((training=='2.11.0+cu130' and current=='2.11.0+cu130') or (training=='2.11.0+cu128' and current in ('2.11.0+cu128','2.11.0+cu130'))):"
assert payload['test199_data.py'].count(old)==1
payload['test199_data.py']=payload['test199_data.py'].replace(old,new).replace('expected training2.11.0+cu128 and CUDA inference2.11.0+cu128/cu130','expected reviewed cu128 inference pairs or exact cu130 training/inference')
pattern=r'(^|/)(best[.]bin|checkpoint[.]bin|.*[.](json|jsonl))$'
assert payload['ce_binding.py'].count(pattern)==1
payload['ce_binding.py']=payload['ce_binding.py'].replace(pattern,r'(^|/)(best[.]bin|epoch[12]/pilot_checkpoint[.]bin|.*[.](json|jsonl))$')
download_pattern=r'(^|/)(best[.]bin|epoch[12]/pilot_checkpoint[.]bin|.*[.](json|jsonl))$'
for name in ['epoch1/pilot_checkpoint.bin','output/epoch2/pilot_checkpoint.bin','input_source/ce/best.bin','epoch2/pilot_checkpoint_receipt.json']:
    assert re.search(download_pattern,name)
for name in ['epoch3/pilot_checkpoint.bin','checkpoint.bin','secret.txt','pilot_patches.npy']:
    assert not re.search(download_pattern,name)
payload['CE_BINDING.json']=(C/'source/CE_BINDING.json').read_text(encoding='utf-8')
evaluation_sha={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}

# Test runtime guard in isolation: no module imports, Torch, or inference.
module=ast.parse(payload['test199_data.py'])
node=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='runtime_policy')
space={};exec(compile(ast.Module(body=[node],type_ignores=[]),'<isolated runtime policy>','exec'),space)
fixtures=[]
for a,b,allowed in [('2.11.0+cu130','2.11.0+cu130',True),('2.11.0+cu128','2.11.0+cu128',True),('2.11.0+cu128','2.11.0+cu130',True),('2.11.0+cu130','2.11.0+cu128',False),('2.11.0+cpu','2.11.0+cpu',False),('2.12.0+cu130','2.11.0+cu130',False)]:
    try:space['runtime_policy'](a,b);accepted=True
    except RuntimeError:accepted=False
    assert accepted==allowed
    fixtures.append(dict(training=a,inference=b,allowed=allowed))
for name,text in payload.items():
    if name.endswith('.py'):compile(text,name,'exec')

header=cell1[:cell1.index('SOURCE_PAYLOADS=') if 'SOURCE_PAYLOADS=' in cell1 else cell1.index('SOURCE_PAYLOADS =')]
# The header includes configuration, run limits, config writer and redaction only.
header=header.replace("CHECKPOINT_ROOT='' # Whole completed Baseline CE43 output, or leave blank and set SOURCE_VERSION.","CHECKPOINT_ROOT='' # Optional WHOLE Baseline SCST v14 output; blank downloads exact v14 by API.")
header=header.replace("RUN_TAG='run1'","RUN_TAG='v14_eval_recovery'")
header=header.replace("WALL_HOURS=10 # Wall stop cap, NOT ETA or GPU-hours; user reports29GPUh.","WALL_HOURS=4 # Wall stop cap including metrics; evaluation only, no training.")
header=header.replace("SOURCE_VERSION = 'ducanh2403/baseline-ce-seed43-fresh-ce10/3'","SOURCE_VERSION = 'ducanh2403/baseline-ce-seed43-fresh-ce10/3'\nRECOVERY_VERSION = 'ducanh2403/baseline-ce-seed43-fresh-ce10/14'")
assert 'SOURCE_PAYLOADS' not in header
routing=next(n for n in tree.body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='ROUTING_PREFLIGHT')
header+='SOURCE_PAYLOADS='+repr(payload)+'\nSOURCE_SHA256='+repr(training_sha)+'\nEVALUATION_SHA256='+repr(evaluation_sha)+'\nROUTING_PREFLIGHT='+repr(ast.literal_eval(routing.value))+'\n'
body=r'''complete=False;phase='source';test_started=False
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,text in SOURCE_PAYLOADS.items():
        raw=text.encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=EVALUATION_SHA256[name]:raise ValueError('Changed evaluation source')
        for root in (SOURCE,preserved):
            target=root/name
            if not target.resolve().is_relative_to(root.resolve()):raise ValueError('Unsafe source path')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    (OUTPUT/'evaluation_source_receipt.json').write_text(json.dumps(dict(
        training_source_sha256=SOURCE_SHA256,evaluation_source_sha256=EVALUATION_SHA256,
        change='Runtime guard accepts observed exact cu130 pair; download includes epoch exports; no training code executed.'),indent=2))
    cfg['source_hashes']=SOURCE_SHA256;cfg['evaluation_source_hashes']=EVALUATION_SHA256
    write_config();sys.path.insert(0,str(SOURCE))
    from ce_binding import obtain,read,sha
    prior=obtain(CHECKPOINT_ROOT,RECOVERY_VERSION,run,SOURCE,OUTPUT,TOKENS,ROUTING_PREFLIGHT)
    roots=[]
    for path in prior.rglob('training_complete.json'):
        data=read(path)
        if data.get('epochs')==2 and data.get('updates')==7082 and data.get('complete'):roots.append(path.parent)
    if len(roots)!=1:raise ValueError('Need exactly one completed SCST v14 output')
    root=roots[0];trained=read(root/'training_complete.json')
    if trained['source_sha256']!='1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc':raise ValueError('Wrong CE source')
    if trained['cumulative_image_events']!=226574:raise ValueError('Incomplete SCST image events')
    source=read(root/'checkpoint_source.json')
    if source['version']!=SOURCE_VERSION or source['epoch']!=8:raise ValueError('Wrong original CE source/version')
    runtime=read(root/'training_runtime.json')
    if runtime['torch_version']!='2.11.0+cu130':raise ValueError('Not the reviewed v14 training runtime')
    expected={1:'dbdf48c2689d709806b38b75eca06767033a6a60acaee84d30dcfb6d4d586d36',
              2:'e9d321d6d8d14f30d6cfc86ea55437fd8761e195e9af03d6eb071cc26dae8ff2'}
    for epoch in (1,2):
        endpoint=root/f'epoch{epoch}';receipt=read(endpoint/'pilot_checkpoint_receipt.json');ident=receipt['identity']
        if (receipt['sha256']!=expected[epoch] or receipt['updates']!=3541*epoch
            or receipt['epoch']!=epoch or receipt['cursor_images']!=113287
            or receipt['source_sha256']!=trained['source_sha256']
            or ident['source_hashes']!=SOURCE_SHA256 or ident['seed']!=4342 or ident['XE_seed']!=43
            or ident['method']!='baseline_parallel3_beam_scst_two_epochs_v1'):
            raise ValueError('Wrong reviewed SCST endpoint/recipe')
        raw=endpoint/'pilot_checkpoint.bin'
        if sha(raw)!=expected[epoch]:raise ValueError('SCST checkpoint SHA mismatch')
        dest=OUTPUT/f'epoch{epoch}';dest.mkdir()
        for name in ('pilot_checkpoint.bin','pilot_checkpoint_receipt.json'):shutil.copy2(endpoint/name,dest/name)
    ce=[x for x in root.rglob('best.bin') if sha(x)==trained['source_sha256']]
    if not ce:raise ValueError('Need original CE43 best8 retained in whole v14 output')
    weights=ce[0];cfg['checkpoint_root']=str(weights)
    binding=read(SOURCE/'CE_BINDING.json');binding['checkpoint']=str(weights);binding['root']=str(weights.parent)
    for path in (SOURCE/'CE_BINDING.json',preserved/'CE_BINDING.json'):path.write_text(json.dumps(binding,indent=2))
    EVALUATION_SHA256['CE_BINDING.json']=hashlib.sha256((SOURCE/'CE_BINDING.json').read_bytes()).hexdigest()
    provenance=json.loads((OUTPUT/'evaluation_source_receipt.json').read_text())
    provenance['evaluation_source_sha256']=EVALUATION_SHA256
    provenance['CE_binding_paths_rebound_only']=True
    (OUTPUT/'evaluation_source_receipt.json').write_text(json.dumps(provenance,indent=2))
    write_config()
    shutil.copy2(root/'training_runtime.json',OUTPUT/'training_runtime.json')
    shutil.copy2(root/'training_complete.json',OUTPUT/'training_complete.json')
    (OUTPUT/'recovery_binding.json').write_text(json.dumps(dict(source_version=RECOVERY_VERSION,
        CE_source_version=SOURCE_VERSION,endpoint_sha256=expected,training_executed=False),indent=2))
    phase='setup'
    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)
    # Keep the reviewed training runtime, rather than replacing it with today's runtime.
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    from full_epoch_data import prepare
    prepare(cfg)
    from baseline_scst_data import bind_valid
    bind_valid(cfg);write_config()
    environment=read(OUTPUT/'environment.json')
    os.environ['PATH']=str(Path(environment['java']).parent)+os.pathsep+os.environ['PATH']
    os.environ['JAVA_HOME']=str(Path(environment['java']).parent.parent)
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
'''
oldmain=''.join(original['cells'][3]['source'])
suffix=oldmain[oldmain.index("    evaluator=SOURCE/'run_csa_per_caption_test.py'"):]
suffix=suffix.replace('training=trained,VALID=valid_results,TEST=result,reranking=False','training=trained,VALID=valid_results,TEST=result,reranking=False,training_executed_in_recovery=False,recovery_source_version=RECOVERY_VERSION')
main=body+suffix
assert "'run_baseline_scst.py','train'" not in main and "'run_baseline_scst.py','preflight'" not in main
for name,s in [('header',header),('run helper',''.join(original['cells'][2]['source'])),('main',main)]:compile(s,name,'exec')
markdown='''# Baseline seed 43 — chấm tiếp VALID/TEST từ SCST v14

Huấn luyện đã xong hai epoch (7.082 update). Notebook này chỉ đọc lại checkpoint, sinh caption và chấm điểm; không train hoặc chọn lại epoch theo TEST. Nguồn API đã khóa: `ducanh2403/baseline-ce-seed43-fresh-ce10/14`. CE nguồn v3, best epoch 8. Epoch SCST 2 là đầu ra TEST cố định.

Chọn GPU T4 x2, Internet ON. Bật Kaggle Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc nguồn. Gắn ba Dataset: `ducanh3/csa-scst-full-karpathy-cache-v1`, `ducanh2403/visual-cache`, `vuthetam/mscoco-2014`. Không cần gắn Output; tải API đúng v14. Giữ nguyên toàn bộ Output v14 để bảo toàn trọng số.

Sửa đúng kiểm tra môi trường: chấp nhận cặp Torch training/inference `2.11.0+cu130`, giữ kiểm SHA và công thức sinh/chấm. Bộ mã huấn luyện và metadata nhận dạng checkpoint giữ nguyên; thay đổi mã đánh giá ghi riêng trong receipt. Không cài lại Torch. Giới hạn 4 giờ là mức dừng, không phải dự báo thời gian. Đã kiểm tra tĩnh; chưa chạy inference thực tế.
'''
nb=dict(original)
nb['cells']=[dict(cell_type='markdown',metadata={},source=markdown.splitlines(keepends=True))]+[dict(cell_type='code',metadata={},source=s.splitlines(keepends=True),execution_count=None,outputs=[]) for s in [header,''.join(original['cells'][2]['source']),main]]
for cell in nb['cells']:
    if cell['cell_type']=='code':
        compile(''.join(cell['source']),'<standard source>','exec')
        compile('\n'.join(cell['source']),'<newline reader>','exec')
path=P/'BASELINE_SCST43_V14_VALID_TEST_RECOVERY_2GPU.ipynb'
path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
assert path.stat().st_size<1_000_000
out=Path('C:/Users/leduc/Downloads')/path.name;out.write_bytes(path.read_bytes())
checks=dict(status='STATIC_PASS_NOT_RUN',notebook=str(out),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest(),runtime_fixtures=fixtures,payloads_compiled=sum(k.endswith('.py') for k in payload),training_source_hashes_preserved=True,neural_execution=False,training_commands_absent=True,source_version='ducanh2403/baseline-ce-seed43-fresh-ce10/14',endpoint_sha256={'1':'dbdf48c2689d709806b38b75eca06767033a6a60acaee84d30dcfb6d4d586d36','2':'e9d321d6d8d14f30d6cfc86ea55437fd8761e195e9af03d6eb071cc26dae8ff2'})
(P/'SCST43_V14_RECOVERY_CHECKS.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(checks,ensure_ascii=False,indent=2))
