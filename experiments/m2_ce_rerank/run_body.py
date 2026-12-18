complete=False;phase='setup'
try:
    for name,code in SOURCES.items():
        raw=code.encode()
        if hashlib.sha256(raw).hexdigest()!=HASHES[name]:raise ValueError('Changed embedded source')
        for root in (SOURCE,OUTPUT/'source'):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    (OUTPUT/'source_receipt.json').write_text(json.dumps(HASHES,indent=2))
    print('Downloading saved TEST beams, no checkpoint or captioner',flush=True)
    with urllib.request.urlopen(URL,timeout=180) as f:packed=f.read(ASSET['bytes']+1)
    if len(packed)!=ASSET['bytes'] or hashlib.sha256(packed).hexdigest()!=ASSET['sha256']:raise ValueError('Changed saved beam archive')
    raw=lzma.decompress(packed)
    if hashlib.sha256(raw).hexdigest()!=ASSET['raw_sha256']:raise ValueError('Changed raw beam archive')
    test=OUTPUT/'TEST';test.mkdir()
    for name,text in json.loads(raw).items():
        if Path(name).name!=name:raise ValueError('Unsafe snapshot entry')
        (test/name).write_text(text,encoding='utf8')
    out=test/'rerank';out.mkdir()
    rr=dict(output=str(out),test_output=str(test),dataset_json=str(COCO_JSON),detections=str(DETECTIONS),
            chair=str(CHAIR),model_cache=str(SOURCE/'hf_cache'),phase_seconds=1800)
    config=SOURCE/'rerank.json';config.write_text(json.dumps(rr,indent=2))
    (out/'protocol.json').write_text(config.read_text())
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'pycocoevalcap==1.2','nltk==3.9.2','future','transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)
    run([sys.executable,'-u',SOURCE/'csa_per_caption_rerank_data.py',config],900)
    scorer=SOURCE/'run_csa_per_caption_rerank.py'
    for mode,cap in (('prefetch',900),('text_preflight',180)):
        run([sys.executable,'-u',scorer,mode,config],cap)
    phase='CLIP'
    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    run([*launch,scorer,'worker',config],1830)
    phase='CPU_environment'
    run([sys.executable,'-c',"from pathlib import Path;from score_prompt_test_extra import environment;environment(Path("+repr(str(test))+"))"],1800)
    CHAIR.mkdir()
    base='https://raw.githubusercontent.com/Maxlinn/CHAIR-metric-standalone/4087a26211aa2339b9a76307cb8f0321ef691d0a/'
    for name,h in {'chair.py':'98728cd2b7fb8b97420b5f3bf14789dcad1d7d980de9c089b82856217387770d','chair.pkl':'73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3'}.items():
        with urllib.request.urlopen(base+name,timeout=180) as f:b=f.read()
        if hashlib.sha256(b).hexdigest()!=h:raise ValueError('Changed CHAIR asset')
        (CHAIR/name).write_bytes(b)
    phase='CPU_metrics'
    run([sys.executable,'-u',scorer,'score',config],5400)
    result=json.loads((out/'result.json').read_text())
    if result['checkpoint_sha256']!=ASSET['checkpoint'] or result['images']!=5000:raise ValueError('Wrong CE model/cohort')
    for k,v in PRIOR['metrics'].items():
        if k!='NLL' and abs(result['metrics']['decoder_rank0'][k]-v)>1e-7:raise ValueError('Changed historical top1 metric '+k)
    for m in result['metrics'].values():m['NLL']=PRIOR['metrics']['NLL']
    result.update(status='M2_CE245_SEED42_TEST_RERANK_COMPLETE',seed=42,CE_epoch=9,
        CE_source=PRIOR['source_version'],original_TEST_source='ducanh2403/2-vi-cai-kia-qua-nhieu/248',
        original_candidate_archive_sha256=ASSET['sha256'],new_caption_decoding=False)
    (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    (OUTPUT/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    print(json.dumps(result,indent=2),flush=True)
    complete=True;phase='complete'
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());traceback.print_exc()
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,phase=phase,training=False,new_caption_decoding=False,weights_changed=False,SCST=False)))
    review=Path(str(OUTPUT)+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.log','.txt','.py'):z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW',review,'KEEP ENTIRE OUTPUT',OUTPUT,flush=True)
