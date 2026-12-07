"""Package approved old runners; no notebook/model execution."""
import ast,copy,hashlib,json,shutil,zipfile
from pathlib import Path
P=Path(__file__).resolve().parent;E=P.parent;DOWNLOAD=Path('C:/Users/leduc/Downloads/CE_SEEDS_SCST43')
def sha(b):return hashlib.sha256(b).hexdigest()
def literals(s):
    out={}
    for n in ast.parse(s).body:
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
            try:out[n.targets[0].id]=ast.literal_eval(n.value)
            except (ValueError,TypeError):pass
    return out
def replace(s,old,new):
    if s.count(old)!=1:raise ValueError('Anchor '+old[:100])
    return s.replace(old,new,1)
def set_literal(s,key,value):
    lines=s.splitlines(keepends=True);n=next(n for n in ast.parse(s).body if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id==key)
    return ''.join(lines[:n.lineno-1])+key+' = '+repr(value)+'\n'+''.join(lines[n.end_lineno:])
def readnb(p):return json.loads(p.read_text(encoding='utf8'))
def source(nb,i):return ''.join(nb['cells'][i]['source'])
SCST_PARENT=E/'baseline_beam_scst/BASELINE_PARALLEL3_V188_BEAM_SCST_2EPOCH_VALID_TEST_2GPU.ipynb'
SCST=readnb(SCST_PARENT);WRAPPER=source(SCST,2);ROUTING=literals(source(SCST,1))['ROUTING_PREFLIGHT']
HELPER=(P/'ce_binding.py').read_text(encoding='utf8');manifest={};ce_hashes={}
def emit(nb,name,payloads,parent):
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            compile(''.join(c['source']),f'{name}:cell{i}','exec');c['execution_count']=None;c['outputs']=[]
    for n,s in payloads.items():
        if n.endswith('.py'):compile(s,n,'exec')
    raw=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf8')
    if len(raw)>=1_000_000:raise ValueError('Kaggle source size')
    (P/name).write_bytes(raw);DOWNLOAD.mkdir(exist_ok=True);(DOWNLOAD/name).write_bytes(raw)
    manifest[name]=dict(bytes=len(raw),sha256=sha(raw),parent=str(parent.relative_to(E)),parent_sha256=sha(parent.read_bytes()),payload_sha256={n:sha(s.encode()) for n,s in payloads.items()})
def ce(kind,seed,resume):
    parent=E/('matched_visual_baseline/BASELINE_MATCHED_PARALLEL3_XE10_2GPU.ipynb' if kind=='BASELINE' else 'bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_SEED42_XE10_2GPU.ipynb')
    nb=readnb(parent);setup=source(nb,1);v=literals(setup);payload=copy.deepcopy(v['SOURCE_PAYLOADS']);origins=copy.deepcopy(v['SOURCE_ORIGINS'])
    for n,s in payload.items():
        if sha(s.encode())!=v['SOURCE_SHA256'][n]:raise ValueError('Parent payload seal')
    payload['csa_full_runtime.py']=replace(payload['csa_full_runtime.py'],"cfg.get('seed')!=42","cfg.get('seed') not in (42,43,44)")
    payload['ce_binding.py']=HELPER
    origins['csa_full_runtime.py']=dict(origins.get('csa_full_runtime.py',{}),multiseed_guard_only=True)
    origins['ce_binding.py']=dict(multiseed_transport_only=True)
    hashes={n:sha(s.encode()) for n,s in payload.items()};ce_hashes[kind]=hashes
    for k,val in [('SOURCE_PAYLOADS',payload),('SOURCE_SHA256',hashes),('SOURCE_ORIGINS',origins),('SEED',seed),('RUN_TAG','resume1' if resume else 'run1'),('WALL_HOURS',8 if resume else 9 if kind=='BASELINE' else 10.5)]:setup=set_literal(setup,k,val)
    setup+='\nSOURCE_VERSION="" # Resume only: exact owner/notebook/version, never latest.\nTOKENS=[]\nROUTING_PREFLIGHT='+repr(ROUTING)+'\ndef redact(text):\n    for token in TOKENS:text=text.replace(token,"[REDACTED]")\n    return text\n'
    execution=source(nb,3)
    marker="    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(commit=REVISION,sha256=SOURCE_SHA256,origins=SOURCE_ORIGINS),indent=2))"
    if resume:
        bootstrap='''
    ns={};exec(compile(SOURCE_PAYLOADS['ce_binding.py'],'ce_binding','exec'),ns)
    prior=ns['obtain'](RESUME_ROOT,SOURCE_VERSION,run,SOURCE,OUTPUT,TOKENS,ROUTING_PREFLIGHT)
    binding=ns['bind'](prior,cfg['method'],SEED,SOURCE_SHA256,False)
    cfg['resume_root']=binding['root'];write_config()
    (OUTPUT/'resume_binding.json').write_text(json.dumps(dict(version=SOURCE_VERSION,**binding),indent=2))
    print('Verified resume seed',SEED,'from update',binding['updates'],'; no fresh fallback',flush=True)
'''
        execution=replace(execution,marker,marker+'\n'+bootstrap)
    else:
        execution=replace(execution,marker,marker+"\n    if RESUME_ROOT:raise ValueError('Use the matching RESUME notebook for existing weights')")
    execution=execution.replace("(OUTPUT/'failure.txt').write_text(traceback.format_exc())","(OUTPUT/'failure.txt').write_text(redact(traceback.format_exc()))")
    name=f'{kind}_CE_SEED{seed}_'+('RESUME' if resume else 'RUN1')+'_2GPU.ipynb'
    intro=f'''# {kind} CE seed{seed} — {'resume exact output' if resume else 'fresh CE10'}

GPU T4x2, Internet ON. Visual B16 / parallel3 / dropout0.2 / FP32 / global32 / CE10 unchanged. No feature sharing or SCST. Best=maxVALID CIDEr; do not select on TEST.

Inputs: ducanh2403/visual-cache; vuthetam/mscoco-2014'''+('; ducanh2403/csa-semantic-banks-v130' if kind=='M2' else '')+'''. Keep full output including best.bin, checkpoint.bin, receipts, identity, evaluations, training log.

'''+('Set SOURCE_VERSION to owner/notebook/version of this seed, enable Kaggle Secret codex (or KAGGLE_API_TOKEN); or mount WHOLE prior output and set RESUME_ROOT. No latest fallback. Resume same optimizer/RNG/cursor and ten-epoch horizon.' if resume else 'No checkpoint input or Secret. If cap saves a partial run, send review ZIP and use matching RESUME notebook; never start fresh to continue.')+'''

M2 run1 has a10.5h stop cap; it is intentionally partial if ten epochs need14–16h. Resume cap8h is a stop limit, not ETA. Baseline run1cap9h. Full TRAIN H5 is read directly, not copied. Static checks locally only; runtime/model checks run on Kaggle by user. CE TEST will be pinned separately after review of actual best checkpoint.
'''
    for i,s in [(0,intro),(1,setup),(2,WRAPPER),(3,execution)]:nb['cells'][i]['source']=s.splitlines(keepends=True)
    emit(nb,name,payload,parent)
def scst():
    nb=copy.deepcopy(SCST);setup=source(nb,1);v=literals(setup);payload=copy.deepcopy(v['SOURCE_PAYLOADS'])
    for n,s in payload.items():
        if sha(s.encode())!=v['SOURCE_SHA256'][n]:raise ValueError('Parent SCST payload seal')
    payload['ce_binding.py']=HELPER
    payload['baseline_test_data.py']=(P/'baseline_test_data.py').read_text(encoding='utf8')
    old="SOURCE_SHA = '1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b'"
    dynamic="import json\nfrom pathlib import Path\nSOURCE_SHA = json.loads(Path(__file__).with_name('CE_BINDING.json').read_text())['sha256']"
    for name in ('contracts.py','run_baseline_scst.py'):payload[name]=replace(payload[name],old,dynamic)
    payload['run_baseline_scst.py']=payload['run_baseline_scst.py'].replace('4242','4342').replace('XE_seed=42','XE_seed=43').replace('baseline42/v188 CE best9','VALID-selected baseline43 CE best')
    # Legacy training-lock asset is no longer imported: CE_BINDING is source-hash sealed at runtime.
    payload.pop('BASELINE_TRAINING_LOCK.json')
    for k,val in [('SOURCE_PAYLOADS',payload),('SOURCE_SHA256',{n:sha(s.encode()) for n,s in payload.items()}),('SOURCE_VERSION',''),('CHECKPOINT_SHA','')]:setup=set_literal(setup,k,val)
    setup=replace(setup,"CHECKPOINT_ROOT='' # Blank: exact version188 API; optional intact file must match SHA.","CHECKPOINT_ROOT='' # Whole completed Baseline CE43 output, or leave blank and set SOURCE_VERSION.")
    setup=setup.replace('baseline_parallel3_v188_beam_scst2_','baseline_parallel3_seed43_beam_scst2_')
    setup+='\nEXPECTED_CE_HASHES='+repr(ce_hashes['BASELINE'])+'\n'
    execution=source(nb,3);a=execution.index('    from checkpoint_input import resolve_mounted');b=execution.index("    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py'",a)
    execution=execution[:a]+'''    from ce_binding import obtain,bind
    prior=obtain(CHECKPOINT_ROOT,SOURCE_VERSION,run,SOURCE,OUTPUT,TOKENS,ROUTING_PREFLIGHT)
    binding=bind(prior,'matched_visual_parallel3_xe10_v1',43,EXPECTED_CE_HASHES,True)
    binding['version']=SOURCE_VERSION or 'mounted_CE43_output_SHA_'+binding['sha256']
    CHECKPOINT_SHA=binding['sha256'];SOURCE_VERSION=binding['version'];weights=Path(binding['checkpoint'])
    raw=json.dumps(binding,indent=2);(SOURCE/'CE_BINDING.json').write_text(raw);(preserved/'CE_BINDING.json').write_text(raw)
    cfg['checkpoint_root']=str(weights);write_config()
    (OUTPUT/'checkpoint_source.json').write_text(json.dumps(dict(seed=43,version=SOURCE_VERSION,epoch=binding['epoch'],sha256=CHECKPOINT_SHA,path=str(weights),binding_sha256=hashlib.sha256(raw.encode()).hexdigest()),indent=2))
'''+execution[b:]
    execution=execution.replace('Exact v188 baseline metadata','Exact CE43 baseline metadata').replace('result.update(seed=42','result.update(seed=43').replace('matched_full_seed=False','matched_full_seed=True').replace("comparison='Full seed43; same recipe, different seed/capacity'","comparison='Full seed43; same SCST recipe and seed; different architecture/capacity'")
    intro='''# Baseline seed43 — two epochs beam SCST + VALID + TEST

Run only after the new Baseline CE43 finishes ten epochs. Set SOURCE_VERSION=owner/notebook/version and enable Kaggle Secret codex/KAGGLE_API_TOKEN; or set CHECKPOINT_ROOT to the whole completed CE43 output. No hardcoded old seed42 checkpoint, no latest. The program verifies completed CE10, first maximum VALID CIDEr, seed43, exact packaged training source hashes and weight SHA before model loading. It does not assume best epoch9.

Inputs: ducanh2403/visual-cache; vuthetam/mscoco-2014; ducanh3/csa-scst-full-karpathy-cache-v1. GPU T4x2, Internet ON. Existing beamSCST2 baseline recipe, internal seed4342 matches Full43. No CE reward/loss added, no rerank. Fixed epoch2 endpoint TEST, not selected on TEST. About6–7h expected, cap10h includes setup/evaluation; not a billing measurement.

If interrupted keep WHOLE output, set RESUME_ROOT and a new RUN_TAG. Preserve CE43 input binding unchanged. Do not substitute other seed/model. No models/scorers were run locally by the agent.
'''
    for i,s in [(0,intro),(1,setup),(3,execution)]:nb['cells'][i]['source']=s.splitlines(keepends=True)
    emit(nb,'BASELINE_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb',payload,SCST_PARENT)
def build():
    for kind in ('BASELINE','M2'):
        for seed in (43,44):
            for resume in (False,True):ce(kind,seed,resume)
    scst()
    (P/'BUILD.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Built',len(manifest),'notebooks; max bytes',max(x['bytes'] for x in manifest.values()),'; no model/notebook execution')
if __name__=='__main__':build()
