"""Assemble two local, source-contained notebooks; no neural imports or execution."""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
METHOD='full_b16_m3_rca_roi_ce10_v1'
STATUS='FULL_B16_M3_RCA_ROI_CE10_COMPLETE'

def once(code,old,new):
    if code.count(old)!=1:raise ValueError('Changed source anchor: '+old[:100])
    return code.replace(old,new,1)

def sources():
    path=ROOT/'experiments/clip_b32_comparison/make_notebooks.py'
    spec=importlib.util.spec_from_file_location('b16_recipe',path);parent=importlib.util.module_from_spec(spec);spec.loader.exec_module(parent)
    nb,setup,src,origins=parent.parent_sources('full');before=dict(src)
    for n in ('rca_pairs.py','rca_model.py','rca_guard.py','test_rca_pairs.py'):
        src[n]=(HERE/n).read_text(encoding='utf-8')
    annotations=(ROOT/'experiments/prompt_region_train_audit/coco_annotations.py').read_text(encoding='utf-8')
    src['rca_annotations.py']=annotations.replace('from audit_data import sha','from real_bank_data import sha')
    src['RCA_PROTOCOL.md']=(HERE/'PROTOCOL.md').read_text(encoding='utf-8')
    runtime=src['csa_full_runtime.py']
    runtime=once(runtime,'from csa_patch_model import CSAPatchCaptioner','from rca_model import RCACaptioner as CSAPatchCaptioner')
    runtime=once(runtime,"    if not cfg.get('csa_per_caption_full') or cfg.get('semantic_strength_gate'):",
        "    if cfg.get('method')!='"+METHOD+"' or cfg.get('seed')!=42 or cfg.get('rca_lambda')!=.05 or not cfg.get('csa_per_caption_full') or cfg.get('semantic_strength_gate') or cfg.get('hybrid_sharing') or cfg.get('feature_storage'):")
    runtime=once(runtime,'    from semantic_data import SemanticContext','    from rca_pairs import RCAContext as SemanticContext\n    from rca_guard import guard\n    guard(cfg,model,wrapped,data,words,rank,device,out,accelerator)')
    runtime=once(runtime,'        p=context.events(data,events,device);optimizer.zero_grad(set_to_none=True)',
        '        p=context.training(data,events,device);optimizer.zero_grad(set_to_none=True)')
    runtime=once(runtime,'        logits=wrapped(x,seq[:,:-1],p);count=', '        logits,aux,aux_weight,_=wrapped(x,seq[:,:-1],p,return_rca=True);count=')
    runtime=once(runtime,'        accelerator.backward(loss);norm=',
        '        dist.all_reduce(aux_weight)\n        loss=loss+cfg[\'rca_lambda\']*aux*(2/max(float(aux_weight),1e-12))\n        accelerator.backward(loss);norm=')
    src['csa_full_runtime.py']=runtime
    runner=src['run_csa_full.py']
    runner=once(runner,'    from semantic_data import SemanticContext','    from rca_pairs import RCAContext as SemanticContext')
    runner=once(runner,'        def predict(net,x,prefix,events):\n            return net(x,prefix,context.events(data,events,device))',
        '        def predict(net,x,prefix,events,rca=False):\n            p=context.training(data,events,device) if rca else context.events(data,events,device)\n            return net(x,prefix,p,return_rca=True) if rca else net(x,prefix,p)')
    runner=once(runner,"        step_est=max(g['full_IO_step_p90_seconds']", "        if not all(read(out/f'rca_guard_rank{r}.json')['passed'] for r in (0,1)):raise ValueError('Missing RCA guards')\n        step_est=max(g['full_IO_step_p90_seconds']")
    runner=runner.replace("schema='clip_patch_full_xe10_v1'","schema='"+METHOD+"'")
    runner=once(runner,"method='csa_structure_patch_prompt_grouped_per_caption_accelerate_v1',software=", "method='"+METHOD+"',rca_lambda=cfg['rca_lambda'],rca_temperature=.1,rca_pair_cache=stage['rca'],software=")
    runner=once(runner,'optimizer.zero_grad(set_to_none=True);logits=predict(wrapped,x,seq[:,:-1],ev);count=',
        'optimizer.zero_grad(set_to_none=True);logits,aux,aux_weight,aux_correct=predict(wrapped,x,seq[:,:-1],ev,rca=True);count=')
    runner=once(runner,"                    if not torch.isfinite(loss):raise ValueError('Nonfinite XE')",
        "                    aux_stats=torch.stack((aux.detach().double(),aux_weight.double(),aux_correct.double()));dist.all_reduce(aux_stats)\n                    loss=loss+cfg['rca_lambda']*aux*(2/max(float(aux_stats[1]),1e-12))\n                    if not torch.isfinite(loss):raise ValueError('Nonfinite joint CE/RCA')")
    runner=once(runner,"NLL=float(total)/int(count[0]),lr=lr", "NLL=float(total)/int(count[0]),RCA=float(aux_stats[0])/max(float(aux_stats[1]),1e-12),RCA_pair_weight=float(aux_stats[1]),RCA_weighted_accuracy=float(aux_stats[2])/max(float(aux_stats[1]),1e-12),lr=lr")
    runner=once(runner,'            stage_semantics(cfg,deadline)','            stage_semantics(cfg,deadline)\n            from rca_pairs import stage_pairs\n            stage_pairs(cfg)')
    src['run_csa_full.py']=runner
    score=src['score_csa_full.py'].replace('csa_structure_patch_prompt_grouped_per_caption_accelerate_v1',METHOD).replace('CSA_PER_CAPTION_FULL_XE10_COMPLETE',STATUS)
    score=once(score,'    save(path,r)',"    r['RCA']=dict(lambda_weight=cfg['rca_lambda'],temperature=.1,branch='M3 object',additional_parameters=0,supervision='CLIP global relative ranking + COCO TRAIN instance filtering')\n    r['limits']+=['RCA-ROI adaptation, not complete RCA-NOC replication; extra TRAIN instance supervision.', 'Raw cached CLS to official B16 projection compatibility assumed, not independently verified.']\n    save(path,r)")
    src['score_csa_full.py']=score
    for n,c in src.items():
        if n.endswith('.py'):compile(c,n,'exec')
        if n not in before:origins[n]={'source':'local RCA-ROI adaptation','path':'experiments/m3_rca/'+n}
        elif c!=before[n]:origins[n]={**origins[n],'rca_adaptation':True,'B16_parent_sha256':hashlib.sha256(before[n].encode()).hexdigest()}
    origins['rca_annotations.py']['path']='experiments/prompt_region_train_audit/coco_annotations.py (sha import only changed)'
    return nb,setup,src,origins,before

def build():
    parent,setup,src,origins,before=sources()
    setup=setup[:setup.index('SOURCE_PAYLOADS =')]
    setup=once(setup,'SEED=42',"BANK_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-semantic-banks-v130')\nPROMPT_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-prompt-full-karpathy-v175')\nRCA_CACHE_ROOT='' # Blank finds exactly one CPU pair-cache manifest under /kaggle/input.\nSEED=42")
    setup=once(setup,'WALL_HOURS=11.5 # Parent stop cap, not ETA/billed quota. Do not auto-extend.',
        'WALL_HOURS=14 # Quota reported15h; cap, not ETA. Kaggle may end the session earlier; preserve output.')
    setup=setup.replace('baseline_matched_parallel3_seed','full_b16_m3_rca_seed').replace('matched_visual_parallel3_xe10_v1',METHOD)
    setup=once(setup,'for p in (VISUAL_CACHE,COCO_JSON):','for p in (VISUAL_CACHE,COCO_JSON,BANK_ROOT,PROMPT_ROOT):')
    setup=once(setup,'semantic=False,',"semantic=True,bank_root=str(BANK_ROOT),prompt_root=str(PROMPT_ROOT),rca_cache_root=RCA_CACHE_ROOT,rca_lambda=.05,")
    hashes={n:hashlib.sha256(c.encode()).hexdigest() for n,c in src.items()}
    suffix='\nSOURCE_PAYLOADS = '+repr(src)+'\nSOURCE_SHA256 = '+repr(hashes)+'\nSOURCE_ORIGINS = '+repr(origins)+'\n'
    setup+=suffix
    run=''.join(parent['cells'][3]['source'])
    run=once(run,"    run([sys.executable,'-u',SOURCE/'test_full_data.py'],120)","    run([sys.executable,'-u',SOURCE/'test_rca_pairs.py'],120)\n    run([sys.executable,'-u',SOURCE/'test_full_data.py'],120)")
    run=run.replace('MATCHED_VISUAL_PARALLEL3_XE10_COMPLETE',STATUS).replace('MATCHED BASELINE FULL10 COMPLETE','FULL B16 + RCA-ROI CE10 COMPLETE')
    run=run.replace('from visual_only_model import VisualOnlyCaptioner;', 'from rca_model import RCACaptioner;').replace('Matched baseline imports PASS','RCA Full imports PASS')
    header='''# Full B/16 + RCA-ROI — CE10, seed42, 2 GPU

Người dùng tự chạy; **T4×2, Internet ON**. Visual B/16, text B/16. Fresh CE10 theo Full cũ: parallel decoder3/dropout.2, global32, FP32/Accelerate1.15/DDP, per-caption, direct H5,177110updates; không RL/rerank/TEST. Thêm CE+0.05 RCA chỉ objectM3, reuse SlotMLP weights; không thêm tham số.

**Chạy notebook CPU `M3_RCA_B16_BUILD_TRAIN_PAIRS_CPU.ipynb` trước**, sau đó Add Input output của lượt CPU này. Bốn Dataset cũ đã điền: visual-cache, mscoco-2014, semantic-banks-v130, prompt-full-karpathy-v175. `RCA_CACHE_ROOT=''` tự tìm đúng một cache; nếu có nhiều, điền folder chứa rca_pairs_manifest.json. Không cần API key/Secret/checkpoint. Không tái chạy CLIP encoder hoặc chuyển full cache.

Khởi đầu mới seed42, best=maxVALID CIDEr; chấm best/endVALID theo evaluator cũ. RCA labels chỉ TRAIN, inference không cần nhãn/teacher. Có thêm supervision annotationTRAIN: đây là RCA-ROI thích nghi, không phải tái lập đủ RCA-NOC. CacheCLS thiếu revision nên khả năng tương thích officialB16 là giả định được công khai, không độc lập xác minh.

Quota báo15h. WALL_HOURS14 là cap chủ động, không ETA/cam kết giới hạn phiênKaggle. Lưu checkpoint mỗi500updates/epoch; nếu platform dừng sớm, giữ toàn bộ Output, đổi RUN_TAG và điền RESUME_ROOT đúng output **armRCA này**. Không resume từ Full cũ/SCST/B32. CUDA/DDP/jointloss guards nằm đầu lượt; static PASS chưa là GPU PASS. Gửi reviewZIP, giữ best.bin/checkpoint.bin và toàn bộ Output.
'''
    def notebook(cells,name):
        nb=dict(parent);nb['cells']=[]
        for kind,code in cells:
            c=dict(cell_type=kind,metadata={},source=code.splitlines(keepends=True))
            if kind=='code':compile(code,name,'exec');c.update(outputs=[],execution_count=None)
            nb['cells'].append(c)
        path=HERE/name;path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8');return path
    full=notebook([('markdown',header),('code',setup),('code',''.join(parent['cells'][2]['source'])),('code',run)],'FULL_B16_M3_RCA_SEED42_XE10_2GPU.ipynb')
    # CPU cache has no CUDA checks, no neural preflight, no optimizer or caption generation.
    cpu_setup=setup[:setup.index('SOURCE_PAYLOADS =')]
    cpu_setup=cpu_setup.replace('WALL_HOURS=14 # Quota reported15h; cap, not ETA. Kaggle may end the session earlier; preserve output.','WALL_HOURS=8 # CPU cap; not GPU quota.')
    cpu_setup=cpu_setup.replace('full_b16_m3_rca_seed{SEED}_{RUN_TAG}','m3_rca_b16_train_pairs_v1')
    cpu_setup=once(cpu_setup,'semantic=True,bank_root=',"annotation_source='',clip_weights='',pair_prepare_seconds=26000,semantic=False,bank_root=")
    cpu_setup+=suffix
    cpu_run='''complete=False
try:
    preserved=OUTPUT/'source';preserved.mkdir()
    for name,code in SOURCE_PAYLOADS.items():
        raw=code.encode('utf-8')
        if Path(name).name!=name or hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed source')
        (SOURCE/name).write_bytes(raw);(preserved/name).write_bytes(raw)
    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(commit=REVISION,sha256=SOURCE_SHA256,origins=SOURCE_ORIGINS),indent=2))
    run([sys.executable,'-u',SOURCE/'test_rca_pairs.py'],120)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'ijson==3.4.0.post0'],180)
    os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
    run([sys.executable,'-c',"from semantic_data import checked_inputs;from real_bank_data import read;checked_inputs(read('config.json'));print('Frozen B16 bank/prompt source PASS',flush=True)"],180)
    run([sys.executable,'-u',SOURCE/'run_csa_full.py','prepare','--config',CONFIG],1800)
    run([sys.executable,'-u',SOURCE/'rca_pairs.py','--config',CONFIG],cfg['pair_prepare_seconds'])
    complete=(OUTPUT/'rca_pairs_manifest.json').is_file()
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,CPU_only=True,encoder_executed=False,training_executed=False)))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.log','.txt','.py','.md'):z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW:',review,flush=True)
    print('KEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    print('Add this CPU notebook Output as Input to FULL_B16_M3_RCA; no full visual-cache copy.',flush=True)
'''
    cpu=notebook([('markdown','''# Cache cặp TRAIN RCA — CPU, chạy trước Full

**Accelerator=None, Internet ON**. Giữ bốn Dataset B/16 cũ đã điền. Không cần GPU/Secret. Không train, không sinh caption, không chạy CLIP vision encoder; chỉ đọc raw CLS đã cache và áp dụng ba tensors projection official. Annotation COCO và frozen weights được tải tự động nếu chưa có, SHA khóa sẵn; không tự cài lại Torch.

Giữ output hoàn tất rồi Add Input output này vào notebook Full. Những file cặp cần dùng nằm trực tiếp trong folder m3_rca_b16_train_pairs_v1. Không tải/repack toàn bộ visual cache. Tạo một lần và tái sử dụng. Cache chỉ Karpathy TRAIN/restval, không dùng caption/annotation VALID/TEST để chọn cặp. Gửi reviewZIP để kiểm coverage trước lượt train dài.
'''),('code',cpu_setup),('code',''.join(parent['cells'][2]['source'])),('code',cpu_run)],'M3_RCA_B16_BUILD_TRAIN_PAIRS_CPU.ipynb')
    manifest=dict(method=METHOD,models_executed=False,source_sha256=hashes,parent_unchanged_sha256={n:hashlib.sha256(c.encode()).hexdigest() for n,c in before.items() if src[n]==c},changed_parent_sources=[n for n in before if src[n]!=before[n]],notebooks={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (cpu,full)})
    (HERE/'BUILD_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Built',cpu.name,full.name,'embedded',len(src),'sources; no model executed')
    return src,before

if __name__=='__main__':build()
