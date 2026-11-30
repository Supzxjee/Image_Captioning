complete=False;phase='source';test_started=False
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,source in SOURCE_PAYLOADS.items():
        if not (SOURCE/name).resolve().is_relative_to(SOURCE.resolve()):raise ValueError('Unsafe embedded path')
        raw=source.encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed embedded source')
        for root in (SOURCE,preserved):
            path=root/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(raw)
    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(sha256=SOURCE_SHA256),indent=2))
    cfg['source_hashes']=SOURCE_SHA256;write_config();sys.path.insert(0,str(SOURCE))
    from checkpoint_input import resolve_mounted
    def checkpoint(root):return resolve_mounted(root,CHECKPOINT_SHA,OUTPUT/'checkpoint_input_report.json')
    if CHECKPOINT_ROOT:
        weights=checkpoint(CHECKPOINT_ROOT);origin='mounted exact v188'
    else:
        from kaggle_secrets import UserSecretsClient
        token=None
        for name in SECRET_NAMES:
            try:value=UserSecretsClient().get_secret(name).strip()
            except Exception:continue
            if value:token=value;break
        if not token:raise RuntimeError('Enable Secret codex/KAGGLE_API_TOKEN with access to ducanh3/version188')
        if token.startswith('sk-'):raise RuntimeError('Use Kaggle token, not a language-model API key')
        TOKENS.append(token)
        run([sys.executable,'-m','pip','install','-q','--target',CLI,'https://github.com/Kaggle/kaggle-cli/archive/6894864ff4095cf98e9e36d3a694ff5fc9ba3818.zip'],600)
        api_env=os.environ.copy()
        for key in ('KAGGLE_API_TOKEN','KAGGLE_USERNAME','KAGGLE_KEY'):api_env.pop(key,None)
        api_env.update(PYTHONPATH=str(CLI),KAGGLE_API_TOKEN=token,PYTHONUNBUFFERED='1')
        run([sys.executable,'-c','SOURCE_VERSION='+repr(SOURCE_VERSION)+'\n'+ROUTING_PREFLIGHT],120,api_env)
        target=OUTPUT/'input_source';target.mkdir()
        run([sys.executable,'-u','-c','from kaggle.cli import main; main()','kernels','output',SOURCE_VERSION,
             '-p',str(target),'--file-pattern','(^|/)best[.]bin$'],1200,api_env)
        weights=checkpoint(target);origin='exact Save Version API download'
    cfg['checkpoint_root']=str(weights);write_config()
    (OUTPUT/'checkpoint_source.json').write_text(json.dumps(dict(seed=42,version=SOURCE_VERSION,
        epoch=9,sha256=CHECKPOINT_SHA,path=str(weights),origin=origin),indent=2))
    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)
    shutil.copyfile(OUTPUT/'cuda_runtime.json',OUTPUT/'training_runtime.json')
    run([sys.executable,'-c',"import torch;from baseline_test_data import validate_checkpoint_state;validate_checkpoint_state(torch.load("+repr(str(weights))+",map_location='cpu',weights_only=False));print('Exact v188 baseline metadata PASS; no model executed')"],120)
    phase='setup'
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    from full_epoch_data import prepare
    prepare(cfg)
    from baseline_scst_data import bind_valid
    bind_valid(cfg);write_config()
    environment=json.loads((OUTPUT/'environment.json').read_text())
    os.environ['PATH']=str(Path(environment['java']).parent)+os.pathsep+os.environ['PATH']
    os.environ['JAVA_HOME']=str(Path(environment['java']).parent.parent)
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    if RESUME_ROOT:
        prior=Path(RESUME_ROOT)
        if prior.resolve()==OUTPUT.resolve():raise ValueError('Resume source and destination must differ')
        # Preserve earlier completed endpoint when resuming within epoch2.
        for epoch in (1,2):
            src=prior/f'epoch{epoch}'
            if src.exists():
                receipt=json.loads((src/'pilot_checkpoint_receipt.json').read_text())
                raw=src/'pilot_checkpoint.bin'
                if (receipt['source_sha256']!=CHECKPOINT_SHA or receipt['epoch']!=epoch
                        or hashlib.file_digest(raw.open('rb'),'sha256').hexdigest()!=receipt['sha256']):
                    raise ValueError('Foreign/damaged resume endpoint')
                dst=OUTPUT/f'epoch{epoch}';dst.mkdir()
                for name in ('pilot_checkpoint.bin','pilot_checkpoint_receipt.json'):shutil.copyfile(src/name,dst/name)
    phase='preflight'
    cfg['train_seconds']=min(2400,PARENT_DEADLINE-time.monotonic()-7200);write_config()
    if cfg['train_seconds']<300:raise TimeoutError('Insufficient guard budget')
    run([*launch,SOURCE/'run_baseline_scst.py','preflight',CONFIG],cfg['train_seconds']+30)
    guards=[json.loads((OUTPUT/f'beam_preflight_rank{rank}.json').read_text()) for rank in (0,1)]
    if not all(g['passed'] and g['trainable_parameters']==29553424 for g in guards):raise ValueError('Baseline preflight incomplete')
    print('Guard PASS; projected2epoch train hours:',round(2*max(g['projected_training_seconds'] for g in guards)/3600,2),
          'peakGiB:',[round(g['peak_allocated_bytes']/1024**3,2) for g in guards],'; not measured full runtime or GPU billing',flush=True)
    phase='training'
    cfg['train_seconds']=PARENT_DEADLINE-time.monotonic()-7200;write_config()
    if cfg['train_seconds']<600:raise TimeoutError('Insufficient training time after setup')
    run([*launch,SOURCE/'run_baseline_scst.py','train',CONFIG],cfg['train_seconds']+60)
    trained=json.loads((OUTPUT/'training_complete.json').read_text())
    if not trained['complete'] or trained['epochs']!=2 or trained['updates']!=7082:raise ValueError('Incomplete two epochs')
    evaluator=SOURCE/'run_csa_per_caption_test.py'
    valid_results={}
    for epoch in (1,2):
        phase=f'VALID_epoch{epoch}'
        out=OUTPUT/phase;out.mkdir()
        for name in ('test_lock.json','stage_receipt.json','test_references.json','vocabulary.json','environment.json','training_runtime.json'):
            shutil.copyfile(OUTPUT/name,out/name)
        endpoint=OUTPUT/f'epoch{epoch}'
        shutil.copyfile(endpoint/'pilot_checkpoint_receipt.json',out/'pilot_checkpoint_receipt.json')
        ev=dict(cfg,output=str(out),endpoint_root=str(endpoint),evaluate_pilot=True,eval_update=3541*epoch,
                scst_epoch=epoch,worker_seconds=min(1800,PARENT_DEADLINE-time.monotonic()-1800))
        config=SOURCE/f'valid{epoch}.json';config.write_text(json.dumps(ev,indent=2))
        if ev['worker_seconds']<300:raise TimeoutError('Weights saved; VALID needs recovery')
        run([*launch,evaluator,'worker','--config',config],ev['worker_seconds']+30)
        for mode,cap in (('tokenize',180),('basic',240),('chair',600)):
            run([sys.executable,'-u',evaluator,mode,'--config',config],cap)
        metrics={}
        for mode in ('basic','chair'):metrics.update(json.loads((out/(mode+'.json')).read_text())['metrics'])
        workers=[json.loads((out/f'worker{rank}.json').read_text()) for rank in (0,1)]
        metrics['NLL']=sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers)
        valid_results[str(epoch)]=dict(epoch=epoch,metrics=metrics,selection='fixed endpoints; no TEST selection')
        (out/'result.json').write_text(json.dumps(valid_results[str(epoch)],indent=2))
        print(phase,metrics,flush=True)
    phase='TEST_stage';test_started=True
    out=OUTPUT/'TEST_epoch2';out.mkdir()
    test_cfg=dict(cfg,split='test',output=str(out),stage=str(SOURCE/'test_stage'),
        endpoint_root=str(OUTPUT/'epoch2'),evaluate_pilot=True,eval_update=7082,scst_epoch=2,cached_reference_ptb=None,
        worker_seconds=min(1800,PARENT_DEADLINE-time.monotonic()-1800))
    config=SOURCE/'test.json';config.write_text(json.dumps(test_cfg,indent=2))
    # Separate process avoids retaining VALID-specific module state when staging TEST.
    run([sys.executable,'-c',"import json;from baseline_scst_data import prepare_test;prepare_test(json.load(open("+repr(str(config))+")))"],900)
    for name in ('environment.json','training_runtime.json'):shutil.copyfile(OUTPUT/name,out/name)
    shutil.copyfile(OUTPUT/'epoch2/pilot_checkpoint_receipt.json',out/'pilot_checkpoint_receipt.json')
    phase='TEST_inference'
    if test_cfg['worker_seconds']<300:raise TimeoutError('Weights saved; TEST inference needs recovery')
    run([*launch,evaluator,'worker','--config',config],test_cfg['worker_seconds']+30)
    phase='TEST_CPU_metrics'
    # Same pinned evaluator assets/setup as previous TEST runs; independent of caption selection.
    run([sys.executable,'-u',evaluator,'environment','--config',config],1200)
    for mode,cap in (('tokenize',180),('basic',240),('meteor',600),('spice',1800),('chair',600),('combine',120)):
        run([sys.executable,'-u',evaluator,mode,'--config',config],cap)
    result=json.loads((out/'result.json').read_text())
    if result['status']!='BASELINE_BEAM_SCST_TEST5000_COMPLETE' or result['images']!=5000:raise ValueError('Incomplete TEST')
    result.update(seed=42,CE_source_version=SOURCE_VERSION,SCST_epochs=2,SCST_updates=7082,
        matched_full_seed=False,comparison='Full seed43; same recipe, different seed/capacity',
        endpoint_sha256=json.loads((OUTPUT/'epoch2/pilot_checkpoint_receipt.json').read_text())['sha256'])
    (out/'result.json').write_text(json.dumps(result,indent=2))
    (OUTPUT/'result.json').write_text(json.dumps(dict(status='BASELINE_BEAM_SCST2_VALID_TEST_COMPLETE',
        training=trained,VALID=valid_results,TEST=result,reranking=False),indent=2,allow_nan=False))
    complete=True
except BaseException:
    (OUTPUT/'failure.txt').write_text(redact(traceback.format_exc()),encoding='utf-8');traceback.print_exc()
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,phase=phase,
        source_version=SOURCE_VERSION,requested_epochs=2,test_started=test_started,reranking=False,
        no_automatic_restart=True,actual_model_execution_by_agent=False),indent=2))
    review=Path(str(OUTPUT)+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(OUTPUT.rglob('*')):
            if path.is_file() and path.suffix in ('.json','.jsonl','.log','.txt','.py','.md'):
                archive.write(path,path.relative_to(OUTPUT))
    print('SEND REVIEW:',review,'\nKEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    print('COMPLETE' if complete else 'INCOMPLETE; preserve weights/captions/cache/log. No automatic retries or recipe changes.',flush=True)
