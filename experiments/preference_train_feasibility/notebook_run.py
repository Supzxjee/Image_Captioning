complete=False;phase='source'
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,source in SOURCE_PAYLOADS.items():
        raw=source.encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed embedded source '+name)
        for dest in (SOURCE,preserved):
            target=dest/name
            if not target.resolve().is_relative_to(dest.resolve()):raise ValueError('Unsafe source path')
            target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(raw)
    cfg['source_hashes']=SOURCE_SHA256;write_config()
    (OUTPUT/'source_receipt.json').write_text(json.dumps(SOURCE_SHA256,indent=2),encoding='utf-8')
    run([sys.executable,'-u',SOURCE/'test_audit.py'],120)
    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)
    phase='checkpoint'
    sys.path.insert(0,str(SOURCE))
    from audit_common import sha,WEIGHT_SHA,VERSION
    if WEIGHT_SHA!=CHECKPOINT_SHA or VERSION!=SOURCE_VERSION:raise ValueError('Changed v202 constants')
    if CHECKPOINT_ROOT:
        mount=Path(CHECKPOINT_ROOT)
        files=[mount] if mount.is_file() else list(mount.rglob('pilot_checkpoint.bin'))
        found=[p for p in files if p.is_file() and sha(p)==CHECKPOINT_SHA]
        if len(found)!=1:raise ValueError('Need exactly one mounted v202 export matching SHA')
        weights=found[0];origin='mounted exact export'
    else:
        from kaggle_secrets import UserSecretsClient
        token=None
        for name in SECRET_NAMES:
            try:value=UserSecretsClient().get_secret(name).strip()
            except Exception:continue
            if value:token=value;break
        if not token:raise RuntimeError('Enable Secret codex or KAGGLE_API_TOKEN with access to source v202')
        TOKENS.append(token)
        run([sys.executable,'-m','pip','install','-q','--no-deps','--target',CLI,
             'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],600)
        env=os.environ.copy()
        for key in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):env.pop(key,None)
        env.update(PYTHONPATH=str(CLI),KAGGLE_API_TOKEN=token,PYTHONUNBUFFERED='1')
        run([sys.executable,'-c','SOURCE_VERSION='+repr(SOURCE_VERSION)+'\n'+ROUTING_PREFLIGHT],120,env)
        target=OUTPUT/'input_source';target.mkdir()
        run([sys.executable,'-u','-c','from kaggle.cli import main; main()','kernels','output',SOURCE_VERSION,
             '-p',target,'--file-pattern','(^|/)beam_scst_epoch2_seed43_v199_run1/pilot_checkpoint[.]bin$'],1200,env)
        found=[p for p in target.rglob('pilot_checkpoint.bin') if sha(p)==CHECKPOINT_SHA]
        if len(found)!=1:raise ValueError('Exact API202 export missing/SHA differs; no fallback')
        weights=found[0];origin='versioned API exact export'
    cfg['checkpoint_root']=str(weights);write_config()
    (OUTPUT/'checkpoint_source.json').write_text(json.dumps(dict(version=VERSION,sha256=WEIGHT_SHA,origin=origin),indent=2))
    phase='CPU_dependencies'
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'ijson==3.4.0','pycocoevalcap==1.2','nltk==3.9.2','future==1.0.0'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE);sys.path.insert(0,str(DEPS))
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    phase='TRAIN_metadata_lock'
    run([sys.executable,'-u',SOURCE/'prepare_inputs.py',CONFIG],1800)
    cfg=json.loads(CONFIG.read_text(encoding='utf-8'))
    environment=json.loads((OUTPUT/'environment.json').read_text())
    os.environ['PATH']=str(Path(environment['java']).parent)+os.pathsep+os.environ['PATH']
    os.environ['JAVA_HOME']=str(Path(environment['java']).parent.parent)
    # Java loaded from an archive preserves read/execute bits; fail before any model if unavailable.
    run([environment['java'],'-version'],60)
    phase='TRAIN_IDF_and_object_labels'
    run([sys.executable,'-u',SOURCE/'score_candidates.py',CONFIG,'prepare'],2400)
    phase='frozen_TRAIN_generation'
    cfg['worker_seconds']=min(7200,PARENT_DEADLINE-time.monotonic()-1800);write_config()
    if cfg['worker_seconds']<300:raise TimeoutError('Insufficient time reserved for frozen inference and review outputs')
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    run([*launch,SOURCE/'generate_candidates.py',CONFIG],cfg['worker_seconds']+30)
    phase='candidate_scoring_and_pairs'
    run([sys.executable,'-u',SOURCE/'score_candidates.py',CONFIG,'score'],1200)
    phase='offline_blind_review'
    run([sys.executable,'-u',SOURCE/'manual_review.py','build',CONFIG],1800)
    complete=True;phase='automatic_complete_manual_pending'
except Exception:
    message=redact(traceback.format_exc());print(message,flush=True)
    (OUTPUT/'failure.txt').write_text(message,encoding='utf-8');raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,phase=phase,
         source_version=SOURCE_VERSION,checkpoint_sha256=CHECKPOINT_SHA,training=False,
         DPO_or_SimPO_executed=False,VALID_TEST_evaluated=False,human_labels_created=False,
         auto_retry=False),indent=2))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(OUTPUT.rglob('*')):
            if not p.is_file() or 'jre' in p.relative_to(OUTPUT).parts or 'assets' in p.relative_to(OUTPUT).parts:continue
            if p.suffix in ('.bin','.npy','.pkl','.tmp','.gz'):continue
            z.write(p,p.relative_to(OUTPUT).as_posix())
    print('SEND REVIEW:',review,'automatic complete:',complete,flush=True)
    print('KEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    print('NO TRAINING. Manual review and shortcut checks are still pending.',flush=True)
