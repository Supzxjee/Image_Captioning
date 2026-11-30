complete=False;phase='source'
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,source in SOURCE_PAYLOADS.items():
        raw=source.encode('utf-8')
        if hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed embedded source')
        for base in (SOURCE,preserved):
            target=base/name
            if not target.resolve().is_relative_to(base.resolve()):raise ValueError('Unsafe source path')
            target.write_bytes(raw)
    (OUTPUT/'notebook_source_receipt.json').write_text(json.dumps(SOURCE_SHA256,indent=2))
    phase='dependencies'
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'ijson==3.4.0'],300)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
    run([sys.executable,'-c','import ijson;from PIL import Image;print("CPU metadata/image libraries ready; no model imports")'],60)
    cfg['wall_seconds']=int(PARENT_DEADLINE-time.monotonic()-30)
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    phase='CPU_audit'
    run([sys.executable,'-u',SOURCE/'run_audit.py',CONFIG],cfg['wall_seconds']+10)
    summary=json.loads((OUTPUT/'summary.json').read_text())
    complete=summary['metadata_complete'] and summary['review_images_complete']
    phase='complete' if complete else 'metadata_complete_review_images_partial'
except Exception:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc(),encoding='utf-8');raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,phase=phase,
         model_executed=False,training=False,CPU_only=True,automatic_retries=False),indent=2))
    archive=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in sorted(OUTPUT.rglob('*')):
            if path.is_file() and 'assets' not in path.relative_to(OUTPUT).parts:
                z.write(path,path.relative_to(OUTPUT).as_posix())
    print('SEND REVIEW:',archive,'complete:',complete,flush=True)
    print('KEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    if not complete:print('Preserve partial metadata/images/log; no automatic retry or training.',flush=True)
