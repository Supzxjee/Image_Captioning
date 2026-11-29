complete=False;phase='source'
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,source in SOURCE_PAYLOADS.items():
        raw=source.encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed embedded source '+name)
        for dest in (SOURCE,preserved):
            path=dest/name
            if not path.resolve().is_relative_to(dest.resolve()):raise ValueError('Unsafe source path')
            path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    cfg['source_hashes']=SOURCE_SHA256;write_config()
    (OUTPUT/'source_receipt.json').write_text(json.dumps(SOURCE_SHA256,indent=2))
    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)
    sys.path.insert(0,str(SOURCE))
    from pilot_data import checkpoint_file,CHECKPOINT_SHA as EXPECTED_SHA,VERSION
    if CHECKPOINT_SHA!=EXPECTED_SHA or SOURCE_VERSION!=VERSION:raise ValueError('Changed source constants')
    phase='checkpoint'
    if CHECKPOINT_ROOT:
        weights=checkpoint_file(CHECKPOINT_ROOT);origin='mounted exact export'
    else:
        from kaggle_secrets import UserSecretsClient
        token=None
        for name in SECRET_NAMES:
            try:value=UserSecretsClient().get_secret(name).strip()
            except Exception:continue
            if value:token=value;break
        if not token:raise RuntimeError('Enable Secret codex or KAGGLE_API_TOKEN with access to ducanh3/version202')
        TOKENS.append(token)
        run([sys.executable,'-m','pip','install','-q','--target',CLI,
             'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],600)
        env=os.environ.copy()
        for key in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):env.pop(key,None)
        env.update(PYTHONPATH=str(CLI),KAGGLE_API_TOKEN=token,PYTHONUNBUFFERED='1')
        run([sys.executable,'-c','SOURCE_VERSION='+repr(SOURCE_VERSION)+'\n'+ROUTING_PREFLIGHT],120,env)
        target=OUTPUT/'input_source';target.mkdir()
        run([sys.executable,'-u','-c','from kaggle.cli import main; main()','kernels','output',SOURCE_VERSION,
             '-p',target,'--file-pattern','(^|/)beam_scst_epoch2_seed43_v199_run1/pilot_checkpoint[.]bin$'],1200,env)
        weights=checkpoint_file(target);origin='exact versioned API export'
    cfg['checkpoint_root']=str(weights);write_config()
    (OUTPUT/'checkpoint_source.json').write_text(json.dumps(dict(version=VERSION,sha256=CHECKPOINT_SHA,origin=origin),indent=2))
    phase='cache'
    from pilot_data import prepare
    prepare(cfg);write_config()
    print('Cache ready: readonly mounted patches; no feature extraction or full patch copy.',flush=True)
    phase='scorer_environment'
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
    environment=json.loads((OUTPUT/'environment.json').read_text())
    os.environ['PATH']=str(Path(environment['java']).parent)+os.pathsep+os.environ['PATH']
    os.environ['JAVA_HOME']=str(Path(environment['java']).parent.parent)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab');from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer;assert PTBTokenizer().tokenize({1:[{'caption':'a dog'}]})[1]"],300)
    run([sys.executable,'-u',CHAIR/'chair.py','--help'],120)
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    # torchrun only launches processes; workers do NOT initialize DDP/NCCL or share gradients.
    phase='preflight';cfg['worker_seconds']=600;write_config()
    run([*launch,SOURCE/'run_pilot.py','preflight',CONFIG],630)
    guards=[json.loads((OUTPUT/arm/'preflight.json').read_text()) for arm in ('control','null')]
    if not all(g['passed'] for g in guards):raise RuntimeError('Paired actual-GPU guards failed')
    if guards[0]['original_tensor_sha256']!=guards[1]['original_tensor_sha256']:
        raise ValueError('Initial arm weights differ')
    phase='paired_adaptation'
    cfg['worker_seconds']=PARENT_DEADLINE-time.monotonic()-3000;write_config()
    if cfg['worker_seconds']<2100:raise TimeoutError('Too little budget for paired pilot and CPU scoring; no training started')
    run([*launch,SOURCE/'run_pilot.py','run',CONFIG],cfg['worker_seconds']+30)
    for arm in ('control','null'):
        receipt=json.loads((OUTPUT/arm/'complete.json').read_text())
        if not receipt['complete'] or receipt['updates']!=500:raise ValueError('No ranking of partial arms')
    phase='CPU_metrics'
    for arm in ('control','null'):
        for point in ('before','after'):
            run([sys.executable,'-u',SOURCE/'score_pilot.py',CONFIG,arm+'/'+point],700)
    run([sys.executable,'-u',SOURCE/'score_pilot.py',CONFIG],180)
    complete=True;phase='complete'
except Exception:
    message=redact(traceback.format_exc());print(message,flush=True)
    (OUTPUT/'failure.txt').write_text(message,encoding='utf-8')
    raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,phase=phase,source_version=SOURCE_VERSION,
         source_checkpoint_sha256=CHECKPOINT_SHA,training_scope='two independent M3-only CE arms,500 updates each',
         test_used=False,reranking=False,auto_restart=False),indent=2))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.rglob('*')):
            if not path.is_file() or 'jre' in path.relative_to(OUTPUT).parts or path.suffix in ('.bin','.npy','.pkl','.tmp'):
                continue
            archive.write(path,path.relative_to(OUTPUT).as_posix())
    print('SEND REVIEW:',review,'complete:',complete,flush=True)
    print('KEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    if not complete:print('INCOMPLETE: preserve weights/captions/cache logs; no automatic retries or partial-model ranking.',flush=True)
