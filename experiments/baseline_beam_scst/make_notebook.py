"""Package existing model/reward/beam code; do not execute models or notebooks."""
import ast
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = 'BASELINE_PARALLEL3_V188_BEAM_SCST_2EPOCH_VALID_TEST_2GPU.ipynb'
SHA = '1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b'


def literals(source):
    values = {}
    for n in ast.parse(source).body:
        if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name):
            try: values[n.targets[0].id] = ast.literal_eval(n.value)
            except (ValueError, TypeError): pass
    return values


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError('Expected one packaging anchor: '+old[:100])
    return source.replace(old, new, 1)


def function(source, name, new):
    n = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    lines = source.splitlines(keepends=True)
    return ''.join(lines[:n.lineno-1])+new+'\n'+''.join(lines[n.end_lineno:])


def training(payload):
    source = payload['run_beam_epoch.py']
    source = function(source, 'validate_resume', '')
    source = once(source, 'from full_epoch_data import FullTrain',
        'from full_epoch_data import FullTrain\nfrom speed_candidate import batch_rows, train_beams_fast\nfrom contracts import validate_resume')
    source = source.replace('from csa_patch_model import CSAPatchCaptioner', 'from visual_only_model import VisualOnlyCaptioner')
    source = source.replace('from csa_per_caption_test_data import checkpoint, validate_checkpoint_state, configure_valid',
                            'from baseline_scst_data import checkpoint, validate_checkpoint_state, configure_valid')
    source = source.replace('a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5', SHA)
    source = source.replace('4342+rank', '4242+rank')
    source = source.replace('seed43/v179 CE best8', 'baseline42/v188 CE best9')
    source = once(source, "model = CSAPatchCaptioner(len(words), ck['model']['core.nouns'], ck['model']['core.verbs'])",
                  'model = VisualOnlyCaptioner(len(words))')
    source = source.replace('53183736', '29553424')
    source = once(source, "method='beam_mean_scst_epoch1_v1'", "method='baseline_parallel3_beam_scst_two_epochs_v1', epochs=2")
    source = once(source, 'seed=4342, XE_seed=43, order=', 'seed=4242, XE_seed=42, order=')
    source = source.replace('train_beams(', 'train_beams_fast(')
    source = once(source, 'x, prompt, ids = data.batch(rows, device)', 'x, prompt, ids = batch_rows(data, rows, device)')
    source = once(source, "('core', 'object_prompt', 'relation_prompt')", "('core.project', 'core.embedding', 'core.decoder', 'core.head')")
    source = once(source, "['core','object_prompt','relation_prompt']", "['core.project','core.embedding','core.decoder','core.head']")
    source = once(source, '        cursor = updates = 0', '        epoch, cursor, updates = 1, 0, 0')
    source = once(source, '            validate_resume(receipt, identity)',
                  '            epoch, cursor, updates = validate_resume(receipt, identity)')
    source = once(source, "if prior['identity'] != identity or prior['updates'] != receipt['updates'] or prior['cursor_images'] != receipt['cursor_images']:",
                  "if any(prior[k] != receipt[k] for k in ('identity','source_sha256','epoch','updates','cursor_images')):")
    source = once(source, "                    identity=identity, rng=states), temp)",
                  "                    identity=identity, epoch=epoch, rng=states), temp)")
    source = once(source, '                    cursor_images=cursor, source_sha256=SOURCE_SHA, identity=identity,',
                  '                    epoch=epoch, cursor_images=cursor, source_sha256=SOURCE_SHA, identity=identity,')
    source = once(source, '            optimizer.load_state_dict(prior[\'optimizer\'])', '''            optimizer.load_state_dict(prior['optimizer'])
            for group in optimizer.param_groups:
                if (group['lr'] != 4e-6 or tuple(group['betas']) != (.9,.99)
                        or group['eps'] != 1e-8 or group['weight_decay'] != 0):
                    raise ValueError('Changed resume Adam settings')
            if updates and not optimizer.state:raise ValueError('Missing resume Adam moments')''')
    start = source.index('        while cursor < IMAGES:')
    end = source.index('        dist.barrier(device_ids=[rank])\n    finally:', start)
    source = source[:start]+'''        checkpoint_now()
        while epoch <= 2:
            while cursor < IMAGES:
                stop = torch.tensor(int(time.monotonic() > deadline-180), device=device)
                dist.all_reduce(stop, op=dist.ReduceOp.MAX)
                if int(stop):
                    checkpoint_now()
                    raise TimeoutError('Partial baseline SCST saved; resume exact epoch/Adam/RNG/cursor')
                stats = update(cursor)
                cursor = min(IMAGES, cursor+32)
                updates += 1
                if updates % 25 == 0 or cursor == IMAGES:
                    if rank == 0:
                        row = dict(epoch=epoch, updates=updates, cursor_images=cursor,
                            SCST=stats[0]/stats[3], mean_beam_reward=stats[1]/stats[3],
                            mean_absolute_advantage=stats[2]/stats[3], last_real_images=int(stats[3]),
                            mean_grad_norm=stats[4]/2, seconds=time.monotonic()-start)
                        with (out/'training.jsonl').open('a', encoding='utf-8') as stream:
                            stream.write(json.dumps(row, allow_nan=False)+'\\n')
                        print('Baseline beam SCST', row, flush=True)
                if updates % 100 == 0 or cursor == IMAGES:checkpoint_now()
            if updates != epoch*STEPS:raise ValueError('Baseline epoch endpoint mismatch')
            if rank == 0:
                endpoint = out/f'epoch{epoch}';endpoint.mkdir(exist_ok=True)
                target, tmp = endpoint/'pilot_checkpoint.bin', endpoint/'pilot_checkpoint.tmp'
                torch.save(dict(model=model.state_dict(),updates=updates,epoch=epoch,source_sha256=SOURCE_SHA),tmp)
                os.replace(tmp,target)
                save(endpoint/'pilot_checkpoint_receipt.json',dict(sha256=sha(target),updates=updates,
                    epoch=epoch,source_sha256=SOURCE_SHA,cursor_images=cursor,identity=identity))
            dist.barrier(device_ids=[rank])
            if epoch == 2:break
            epoch, cursor = epoch+1, 0
            checkpoint_now()
        if rank == 0:
            save(out/'training_complete.json',dict(complete=True,epochs=2,updates=updates,
                epoch_images=IMAGES,cumulative_image_events=2*IMAGES,source_sha256=SOURCE_SHA,
                test_used=False,reranking=False,seconds=time.monotonic()-start,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device)))
''' + source[end:]
    return source


def evaluator(source):
    source = function(source, 'contracts', '''def contracts(cfg):
    import baseline_scst_data as module
    module.configure_valid(cfg)
    return module
''')
    source = function(source, 'checked_weights', '''def checked_weights(cfg):
    import torch
    d=contracts(cfg);root=Path(cfg['endpoint_root'])
    receipt=read(root/'pilot_checkpoint_receipt.json');path=root/'pilot_checkpoint.bin'
    if (receipt['updates']!=cfg['eval_update'] or receipt['epoch']!=cfg['scst_epoch']
            or receipt['source_sha256']!=d.CHECKPOINT_SHA or sha(path)!=receipt['sha256']):
        raise ValueError('Wrong baseline SCST endpoint')
    if (receipt['identity']['method']!='baseline_parallel3_beam_scst_two_epochs_v1'
            or receipt['identity']['source_hashes']!=cfg['source_hashes']):
        raise ValueError('Endpoint belongs to another SCST recipe')
    ck=torch.load(path,map_location='cpu',weights_only=False)
    if any(ck[k]!=receipt[k] for k in ('updates','epoch','source_sha256')):
        raise ValueError('SCST export and receipt differ')
    runtime=read(Path(cfg['output'])/'training_runtime.json')['torch_version']
    return ck,d.runtime_policy(runtime,str(torch.__version__))
''')
    start = source.index('        context=None\n')
    end = source.index('        model=model.to(device);', start)
    source = source[:start]+'''        from visual_only_model import VisualOnlyCaptioner,VisualOnlyContext
        model=VisualOnlyCaptioner(len(words));context=VisualOnlyContext(cfg['stage'])
''' + source[end:]
    source = once(source, 'model.eval();rows=[];images=', 'model.requires_grad_(False);model.eval();rows=[];beams=[];images=')
    marker = "                for i,s,v in zip(index.tolist(),seq[:,0].cpu().tolist(),scores[:,0].cpu().tolist()):"
    source = once(source, marker, '''                for i,sequences,values in zip(index.tolist(),seq.cpu().tolist(),scores.cpu().tolist()):
                    beams.append(dict(coco_id=int(data['ids'][i]),candidates=[dict(ids=s,caption=text_from_ids(s,words),logprob=float(v)) for s,v in zip(sequences,values)]))
''' + marker)
    source = once(source, "            save(out/f'captions_rank{rank}.json',rows)",
                  "            save(out/f'captions_rank{rank}.json',rows)\n            save(out/f'beams_rank{rank}.json',beams)")
    source = once(source, "caption_sha256=sha(out/f'captions_rank{rank}.json'),runtime_policy=policy",
                  "caption_sha256=sha(out/f'captions_rank{rank}.json'),beams_sha256=sha(out/f'beams_rank{rank}.json'),runtime_policy=policy")
    # Parent scorer expects a receipt in each phase output, copied by the orchestrator.
    source = source.replace("gts=read(cfg['cached_reference_ptb']);hyp=tok.tokenize(",
        "gts=read(cfg['cached_reference_ptb']) if cfg.get('cached_reference_ptb') else tok.tokenize({r['coco_id']:[dict(caption=s) for s in r['references']] for r in refs});hyp=tok.tokenize(")
    source = source.replace("status='CSA_PER_CAPTION_BEST9_TEST5000_COMPLETE' if cfg.get('semantic') else 'CLIP_PATCH_199_TEST5000_COMPLETE'",
                            "status='BASELINE_BEAM_SCST_TEST5000_COMPLETE'")
    source = source.replace("checkpoint_sha256=contracts(cfg).CHECKPOINT_SHA,source_version=contracts(cfg).lock()['source_version'],epoch=contracts(cfg).lock()['epoch'],metrics=metrics",
        "checkpoint_sha256=read(out/'pilot_checkpoint_receipt.json')['sha256'],CE_source_version=contracts(cfg).VERSION,epoch=cfg['scst_epoch'],metrics=metrics")
    return source


def build():
    parent = ROOT/'experiments/beam_scst_epoch1/BEAM_SCST_FULL_EPOCH1_SEED43_V179_V2_2GPU.ipynb'
    nb = json.loads(parent.read_text(encoding='utf-8'))
    values = literals(''.join(nb['cells'][1]['source']))
    payload = dict(values['SOURCE_PAYLOADS'])
    baseline_nb = ROOT/'experiments/matched_visual_baseline/BASELINE_MATCHED_PARALLEL3_V188_TEST5000_API_2GPU.ipynb'
    bp = literals(''.join(json.loads(baseline_nb.read_text(encoding='utf-8'))['cells'][1]['source']))['SOURCE_PAYLOADS']
    for name in ('visual_only_model.py','baseline_test_data.py','BASELINE_TRAINING_LOCK.json'):
        payload[name] = bp[name]
    # Exact retained architecture source hashes must agree with the successful CE baseline.
    for name in ('csa_patch_model.py','bank_layers.py','semantic_patch_model.py','memory_fusion.py'):
        if payload[name] != bp[name]:raise ValueError('Baseline/Full architecture source differs: '+name)
    for name in ('contracts.py','baseline_scst_data.py','PROTOCOL.md'):
        payload[name] = (HERE/name).read_text(encoding='utf-8')
    payload['speed_candidate.py'] = (ROOT/'experiments/beam_scst_epoch1/speed_candidate.py').read_text(encoding='utf-8')
    payload['full_epoch_data.py'] = once(payload['full_epoch_data.py'],
        'from semantic_data import SemanticContext\n        self.roots',
        'from visual_only_model import VisualOnlyContext as SemanticContext\n        self.roots')
    payload['run_baseline_scst.py'] = training(payload)
    del payload['run_beam_epoch.py']
    payload['run_csa_per_caption_test.py'] = evaluator(payload['run_csa_per_caption_test.py'])
    for name in ('make_test199_notebook.py','test_test199.py','test_semantic_test.py','run_test199.py'):
        payload.pop(name, None) # Old builders/tests are not notebook runtime dependencies.
    hashes = {k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}
    config = (HERE/'notebook_config.py').read_text(encoding='utf-8')
    config += '\nSOURCE_PAYLOADS='+repr(payload)+'\nSOURCE_SHA256='+repr(hashes)+'\n'
    config += 'ROUTING_PREFLIGHT='+repr(values['ROUTING_PREFLIGHT'])+'\n'
    run = (HERE/'notebook_run.py').read_text(encoding='utf-8')
    intro = '''# Baseline parallel3 — hai epoch beam SCST + VALID/TEST

GPU T4×2, Internet ON. Gắn ba Dataset: `ducanh3/csa-scst-full-karpathy-cache-v1`, `vuthetam/mscoco-2014`, `ducanh2403/visual-cache` (chỉ lấy5000TESTpatch). Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` đọc được notebookducanh3/version188. Không cần gắn output checkpoint: API tải đúngv188 best.bin và kiểm SHA; không latest/fallback. Không dán token vào notebook/chat.

Giữ baseline29.553.424tham số, decoder parallel3/dropout0.2. CE seed42 best9 → pure beam-mean SCST hai epoch/global32/FP32/DDP/Adam4e-6. Reward chỉ TRAIN. Preflight6update bị bỏ; train khởi đầu lại đúngCE. Epoch1/2 lưu riêng và latest có Adam/RNG/cursor để resume, không restart khi cap. TRAINcache đã có, không chạy lại CLIP/UPT/YOLO hay chép fullpatch.

VALID5000/basic+CHAIR+NLL cho cả hai endpoint; endpoint2 cố định được chấm TEST5000 đủ8chỉ số, lưu cả5beam. Không rerank baseline: so trước rerank với Full SCST2 CIDEr132.5474;132.8530 là Full+rerank. Không chọn endpoint theo TEST, không tựepoch3. **Khác seed** baseline42/Full43 và khác tổng tham số; chưa phải phép tách riêng căn chỉnh đồngseed.

Bạn báo29giờquota. Cap10hwall/phiên gồmsetup/eval, reserve2h sau train; đây không phải ETA hay khẳng định GPUquota đủ theo từng chế độ tính. Khi lỗi giữ toàn bộ Output; reviewZIP chứa log/source/receipt/caption/score, không chứa trọng số. Nếu resume điền nguyên output cũ ở RESUME_ROOT; source/cache/software phải trùng. Agent chỉ compile/metadata/mock, chưa chạy API thật/CUDA/model/Java/scorer.
'''
    for i,s in ((0,intro),(1,config),(3,run)):
        nb['cells'][i]['source'] = s.splitlines(keepends=True)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':
            compile(''.join(c['source']),f'cell{i}','exec');c['execution_count']=None;c['outputs']=[]
    for k,v in payload.items():
        if k.endswith('.py'):compile(v,k,'exec')
    target = HERE/NAME
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    manifest = dict(parent=str(parent.relative_to(ROOT)),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        baseline_parent=str(baseline_nb.relative_to(ROOT)),baseline_parent_sha256=hashlib.sha256(baseline_nb.read_bytes()).hexdigest(),
        source_version='ducanh3/notebook7bc83c4c76/188',checkpoint_sha256=SHA,
        seed=42,full_comparator_seed=43,epochs=2,updates=7082,user_GPU_hours=29,
        source_sha256=hashes,notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
        models_API_or_notebook_executed=False)
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    print(NAME,len(payload),'embedded files; unrun')
    return nb,payload


if __name__=='__main__':build()
