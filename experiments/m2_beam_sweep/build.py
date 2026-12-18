from pathlib import Path
import ast,json,hashlib
P=Path(__file__).resolve().parent;R=P.parents[1]
nb=json.loads((R/'experiments/bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_V245_TEST5000_API_2GPU.ipynb').read_bytes())
def lit(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
setup=''.join(nb['cells'][1]['source']);payload=lit(setup,'SOURCE_PAYLOADS')
s=payload['test199_data.py'];s='import os\n'+s
s=s.replace("lock['beam_width']!=5","lock['beam_width']!=beam_width()")
s=s.replace("def lock():return validate_lock(read(HERE/'TEST199_LOCK.json'))",'''def beam_width():
    width=int(os.environ.get('M2_SWEEP_WIDTH','5'))
    if width not in (3,5,7,10):raise ValueError('Allowed widths 3,5,7,10')
    return width

def lock():
    value=read(HERE/'TEST199_LOCK.json');value['beam_width']=beam_width()
    return validate_lock(value)''')
payload['test199_data.py']=s
s=payload['run_csa_per_caption_test.py']
s=s.replace('rows=[];beams=[];images=', 'rows=[];beams=[];beam_seconds=0.;images=')
a="                seq,scores=beam_search(model,memory,width=locked['beam_width'],maximum=locked['max_new_tokens'])"
assert s.count(a)==1
s=s.replace(a,"                torch.cuda.synchronize(device);beam_started=time.perf_counter()\n"+a+"\n                torch.cuda.synchronize(device);beam_seconds+=time.perf_counter()-beam_started")
s=s.replace("images=len(rows),NLL_sum=", "images=len(rows),beam_search_seconds=beam_seconds,beam_width=locked['beam_width'],NLL_sum=")
s=s.replace('beam_width=5,max_new_tokens=20','beam_width=contracts(cfg).lock()[\'beam_width\'],max_new_tokens=20')
payload['run_csa_per_caption_test.py']=s
setup=setup.split('\nSOURCE_PAYLOADS = ',1)[0].replace('WALL_HOURS=2','WALL_HOURS=4').replace('m2_only_bank_alignment_v245_test5000','m2_ce245_seed42_beam_sweep')
setup+="\nos.environ['M2_SWEEP_WIDTH']='5'\n"
setup+='SOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})+'\n'
body=''.join(nb['cells'][3]['source'])
start=body.index("    cfg['worker_seconds']=min(1800,")
end=body.index('except BaseException:',start)
loop='''    launch=[sys.executable,'-u','-m','torch.distributed.run','--standalone','--nnodes=1','--nproc_per_node=2','--max_restarts=0']
    common=OUTPUT
    results={}
    for width in (5,3,7,10):
        phase='beam_'+str(width)
        arm=common/phase;arm.mkdir()
        for name in ('test_lock.json','stage_receipt.json','test_references.json','vocabulary.json','environment.json','checkpoint_source.json'):
            shutil.copyfile(common/name,arm/name)
        lock_data=json.loads((arm/'test_lock.json').read_text());lock_data['beam_width']=width
        (arm/'test_lock.json').write_text(json.dumps(lock_data,indent=2))
        os.environ['M2_SWEEP_WIDTH']=str(width)
        cfg['output']=str(arm);cfg['worker_seconds']=min(2700,PARENT_DEADLINE-time.monotonic()-600)
        CONFIG.write_text(json.dumps(cfg,indent=2));(arm/'protocol.json').write_text(CONFIG.read_text())
        if cfg['worker_seconds']<300:raise TimeoutError('Insufficient time for next width, preserve completed arms')
        evaluator=SOURCE/'run_csa_per_caption_test.py'
        run([*launch,evaluator,'worker','--config',CONFIG],cfg['worker_seconds']+30)
        if width==5:
            for rank,expected in enumerate(BEAM5_CAPTION_SHA):
                if hashlib.sha256((arm/f'captions_rank{rank}.json').read_bytes()).hexdigest()!=expected:
                    raise ValueError('Beam5 captions differ from original CE TEST248, preserve for review')
        for mode,cap in (('tokenize',180),('basic',240),('meteor',600),('spice',1800),('chair',600),('combine',120)):
            run([sys.executable,'-u',evaluator,mode,'--config',CONFIG],cap)
        result=json.loads((arm/'result.json').read_text())
        if result['beam_width']!=width or result['checkpoint_sha256']!=CHECKPOINT_SHA:raise ValueError('Wrong sweep binding')
        if width==5:
            for key,value in BEAM5_METRICS.items():
                if abs(result['metrics'][key]-value)>1e-7:raise ValueError('Beam5 control mismatch '+key)
        workers=[json.loads((arm/f'worker{rank}.json').read_text()) for rank in (0,1)]
        result['timing']=dict(worker_max_seconds=max(w['seconds'] for w in workers),
            beam_search_max_seconds=max(w['beam_search_seconds'] for w in workers),
            beam_search_ms_per_image=1000*max(w['beam_search_seconds'] for w in workers)/5000,
            note='Aggregate two-GPU throughput; beam search time excludes encoding, loading, NLL and metrics. Single run, no dedicated timing repetitions.')
        results[str(width)]=result
        (arm/'result.json').write_text(json.dumps(result,indent=2))
        (common/'partial_results.json').write_text(json.dumps(results,indent=2))
    (common/'result.json').write_text(json.dumps(dict(status='M2_CE42_BEAM_SWEEP_COMPLETE',results=results,
        checkpoint_sha256=CHECKPOINT_SHA,selection='beam5 remains fixed; sensitivity analysis only',training=False,reranking=False),indent=2))
    complete=True
'''
body=body[:start]+loop+body[end:]
ref=R/'.git/m2ce245/TEST'
setup+='BEAM5_CAPTION_SHA = '+repr([hashlib.sha256((ref/f'captions_rank{i}.json').read_bytes()).hexdigest() for i in (0,1)])+'\n'
setup+='BEAM5_METRICS = '+repr(json.loads((ref/'rerank/result.json').read_bytes())['metrics']['decoder_rank0'])+'\n'
# Only scalar metric values enter the comparison.
setup=setup[:setup.index('BEAM5_METRICS = ')]+ 'BEAM5_METRICS = '+repr({k:v for k,v in json.loads((ref/'rerank/result.json').read_bytes())['metrics']['decoder_rank0'].items() if isinstance(v,(int,float)) and k not in ('mean_words','short_le2')})+'\n'
intro='''# M2 CE seed42 v245 · beam 3/5/7/10
T4x2, Internet ON. Gắn ducanh2403/visual-cache và vuthetam/mscoco-2014. Bật Secret codex hoặc KAGGLE_API_TOKEN có quyền đọc ducanh2403/2-vi-cai-kia-qua-nhieu/245. CHECKPOINT_ROOT trống sẽ tải best.bin đúngversion/SHA. Không cần detector/prompt Dataset.

Quét giải mã độc lập trên cùng checkpoint, stage TEST một lần. Beam5 chạy trước để kiểm caption SHA và metric gốc. Chấm đủ BLEU1/4, METEOR, ROUGE-L, CIDEr, SPICE, CHAIRs/i, recall/NLL. Không rerank, không train. Cap4h là giới hạn toàn lượt, không dự báo thời gian. Giữ Output nếu lỗi để chấm lại từ caption. Beam5 giữ là cấu hình báo cáo, không dùng TEST chọn width mới.

Gửi m2_ce245_seed42_beam_sweep_review.zip. Local chỉ static/mock, chưa chạy GPU/scorer.
'''
for i,s in [(0,intro),(1,setup),(3,body)]:nb['cells'][i]['source']=s.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
for k,v in payload.items():
 if k.endswith('.py'):compile(v,k,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE245_SEED42_BEAM_SWEEP_2GPU.ipynb'
(P/name).write_bytes(raw);(Path.home()/'Downloads'/name).write_bytes(raw)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),training=False,model_run=False,scorer_run=False),indent=2)+'\n')
print(name,len(raw))
