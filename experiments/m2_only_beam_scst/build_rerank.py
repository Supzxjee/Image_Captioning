"""Extend the delivered notebook; leave all training payload bytes untouched."""
import ast,hashlib,json,shutil
from pathlib import Path
P=Path(__file__).resolve().parent
NAME='M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_RERANK_2GPU.ipynb'
def digest(x):return hashlib.sha256(x).hexdigest()
def literal(source,key):
 for node in ast.parse(source).body:
  if isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id==key for t in node.targets):return ast.literal_eval(node.value)
 raise KeyError(key)
def build():
 parent=P/'M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb'
 nb=json.loads(parent.read_text(encoding='utf8'))
 old=json.loads((P.parent/'beam_scst_epoch2/BEAM_SCST_EPOCH2_FROM_V199_VALID_TEST_RERANK_2GPU.ipynb').read_text(encoding='utf8'))
 ref=next(literal(''.join(c['source']),'TEST_PAYLOADS') for c in old['cells'] if c['cell_type']=='code' and 'TEST_PAYLOADS=' in ''.join(c['source']))
 names=['captioning/__init__.py','csa_per_caption_rerank_data.py','run_csa_per_caption_rerank.py','captioning/object_consistency.py','captioning/multiscore_reranking.py']
 payload={k:ref[k] for k in names}
 policy=json.loads(ref['RERANK_TEST_INPUTS.json'])
 payload['RERANK_TEST_INPUTS.json']=json.dumps({k:policy[k] for k in ('clip','frozen_selector')},indent=2)
 data=payload['csa_per_caption_rerank_data.py']
 data=data.replace("source = read(test/'test_lock.json')","source = dict(read(test/'test_lock.json'), checkpoint_sha256=read(test/'pilot_checkpoint_receipt.json')['sha256'])")
 # The existing cohort/reference SHA and every beam/caption receipt remain checked.
 payload['csa_per_caption_rerank_data.py']=data
 runner=payload['run_csa_per_caption_rerank.py']
 runner=runner.replace("    save(out / 'selected_ranks.json', chosen)","""    save(out / 'selected_ranks.json', chosen)
    audit=[]
    for row,beam in zip(inputs,beams):
        scores=scored[row['coco_id']]['clipscore']
        enriched=[dict(c,clipscore=float(s)) for c,s in zip(beam['candidates'],scores)]
        selected,details=rerank_multiscore(dict(candidates=enriched),row['detected'],0.4,0.3)
        audit.append(dict(coco_id=row['coco_id'],selected_rank=selected['original_rank'],candidates=details))
    save(out/'candidate_scores.json',audit)
    save(out/'candidate_provenance.json',dict(checkpoint_sha256=lock['checkpoint_sha256'],
        beams_sha256={str(r):sha(Path(cfg['test_output'])/f'beams_rank{r}.json') for r in (0,1)},
        selector=lock['selector'],new_caption_decoding=False))""")
 payload['run_csa_per_caption_rerank.py']=runner
 setup=''.join(nb['cells'][1]['source'])
 setup=setup.replace("RESUME_ROOT=''", "DETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')\nRESUME_ROOT=''")
 setup=setup.replace('COCO_JSON,VISUAL_CACHE):','COCO_JSON,VISUAL_CACHE,DETECTIONS):')
 setup=setup.replace("m2_only_v232_seed43_beam_scst2_{RUN_TAG}","m2_only_v232_seed43_beam_scst2_rerank_{RUN_TAG}")
 setup+='\nRERANK_PAYLOADS = '+repr(payload)+'\nRERANK_SHA256 = '+repr({k:digest(v.encode()) for k,v in payload.items()})+'\n'
 body=''.join(nb['cells'][3]['source'])
 anchor="    phase='setup'"
 pre="""    phase='rerank_input_preflight'
    if hashlib.file_digest(DETECTIONS.open('rb'),'sha256').hexdigest()!='498825daf8f8773a1c92f4111dc4ccf1f4296343f952b486e0aa56caf82ec04c':
        raise ValueError('Changed frozen detector cache')
    records=[r for r in json.loads(COCO_JSON.read_text())['images'] if r['split']=='test']
    expected_names={r['filename'] for r in records}
    jpeg_names=[p.name for p in COCO_JSON.parent.rglob('*.jpg') if p.name in expected_names]
    if len(expected_names)!=5000 or len(jpeg_names)!=5000 or set(jpeg_names)!=expected_names:
        raise ValueError('Rerank requires all 5000 unambiguous TEST JPEGs in mscoco-2014')
"""
 body=body.replace(anchor,pre+anchor,1)
 anchor="    (OUTPUT/'result.json').write_text(json.dumps(dict(status='M2_ONLY_BEAM_SCST2_VALID_TEST_COMPLETE',"
 i=body.index(anchor)
 j=body.index('    complete=True',i)
 body=body[:i]+"""    # Publish completed training/top1 independently before any optional rerank/scorer.
    summary=dict(status='M2_ONLY_BEAM_SCST2_TOP1_COMPLETE',training=trained,VALID=valid_results,TEST=result,reranking=False)
    (OUTPUT/'result.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
    phase='TEST_rerank_setup'
    rerank_source=SOURCE/'rerank_source';rerank_source.mkdir()
    for name,source in RERANK_PAYLOADS.items():
        raw=source.encode('utf8')
        if hashlib.sha256(raw).hexdigest()!=RERANK_SHA256[name]:raise ValueError('Changed rerank source')
        for root in (rerank_source,OUTPUT/'rerank_source'):
            p=root/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    binding=dict(checkpoint_sha256=result['endpoint_sha256'])
    for root in (rerank_source,OUTPUT/'rerank_source'):
        (root/'REPLAY_RECEIPTS.json').write_text(json.dumps(binding,indent=2))
    (OUTPUT/'rerank_source_receipt.json').write_text(json.dumps(RERANK_SHA256,indent=2))
    rerank_out=out/'rerank';rerank_out.mkdir()
    rr=dict(output=str(rerank_out),test_output=str(out),dataset_json=str(COCO_JSON),detections=str(DETECTIONS),
        chair=str(CHAIR),model_cache=str(SOURCE/'hf_cache'),phase_seconds=1200)
    rr_config=SOURCE/'rerank.json';rr_config.write_text(json.dumps(rr,indent=2))
    (rerank_out/'protocol.json').write_text(rr_config.read_text())
    rr_env=os.environ.copy()
    rr_env.update(PYTHONPATH=os.pathsep.join((str(DEPS),str(rerank_source),str(SOURCE))),
                  USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false')
    run([sys.executable,'-u',rerank_source/'csa_per_caption_rerank_data.py',rr_config],600,rr_env)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2'],300)
    reranker=rerank_source/'run_csa_per_caption_rerank.py'
    for mode,cap in (('prefetch',900),('text_preflight',180)):
        run([sys.executable,'-u',reranker,mode,rr_config],cap,rr_env)
    phase='TEST_rerank_CLIP'
    run([*launch,reranker,'worker',rr_config],1230,rr_env)
    phase='TEST_rerank_CPU_metrics'
    run([sys.executable,'-u',reranker,'score',rr_config],5400,rr_env)
    ranked=json.loads((rerank_out/'result.json').read_text())
    if (ranked['status']!='CSA_PER_CAPTION_FIXED_RERANK_TEST5000_COMPLETE' or ranked['images']!=5000
        or ranked['checkpoint_sha256']!=result['endpoint_sha256']):raise ValueError('Incomplete rerank')
    for metrics in ranked['metrics'].values():metrics['NLL']=result['metrics']['NLL']
    (rerank_out/'result.json').write_text(json.dumps(ranked,indent=2,allow_nan=False))
    summary.update(status='M2_ONLY_BEAM_SCST2_VALID_TEST_RERANK_COMPLETE',TEST_rerank=ranked,reranking=True)
    (OUTPUT/'result.json').write_text(json.dumps(summary,indent=2,allow_nan=False))
"""+body[j:]
 body=body.replace('test_started=test_started,reranking=False,','test_started=test_started,reranking=True,')
 intro=''.join(nb['cells'][0]['source']).replace('VALID/TEST','VALID/TEST + fixed rerank').replace('Ba Dataset cần gắn:', 'Bốn Dataset cần gắn:').replace('3. `vuthetam/mscoco-2014`','3. `vuthetam/mscoco-2014` (cần JPEG TEST cho CLIP)\n4. `ducanh2403/objectdetectionecache`')
 intro=intro.replace('**Không rerank** trong lượt này.','Sau TEST, tái dùng năm beam cho rerank cố định **D/C/O=0,3/0,4/0,3**; không decode lại/không tuning. VALID1/2 giữ top1. Kết quả top1 và rerank lưu riêng; không cần cache prompt M3.')
 intro=intro.replace('m2_only_v232_seed43_beam_scst2_run1_review.zip','m2_only_v232_seed43_beam_scst2_rerank_run1_review.zip')
 for idx,src in ((0,intro),(1,setup),(3,body)):nb['cells'][idx]['source']=src.splitlines(keepends=True)
 for c in nb['cells']:
  if c['cell_type']=='code':
   for sep in ('','\n'):compile(sep.join(c['source']),'notebook','exec')
 for name,src in payload.items():
  if name.endswith('.py'):compile(src,name,'exec')
 raw=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode()
 assert len(raw)<1000000
 (P/NAME).write_bytes(raw);shutil.copy2(P/NAME,Path('C:/Users/leduc/Downloads')/NAME)
 (P/'RERANK_BUILD.json').write_text(json.dumps(dict(notebook=NAME,bytes=len(raw),sha256=digest(raw),parent_sha256=digest(parent.read_bytes()),rerank_payload_sha256={k:digest(v.encode()) for k,v in payload.items()},training_changed=False,model_run=False,scorer_run=False),indent=2)+'\n')
 print(NAME,len(raw),digest(raw))
if __name__=='__main__':build()


