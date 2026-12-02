"""Source-contained B32 notebooks, derived from the two proven B16 recipes."""
import ast
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tokenize

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'experiments/matched_visual_baseline/BASELINE_MATCHED_PARALLEL3_XE10_2GPU.ipynb'
FULL=ROOT/'experiments/clip_patch_baseline/CSA_PER_CAPTION_H5_SEED43_XE10_2GPU.ipynb'
REVISION='5eb012279e6fd0b5e47a56710ed5e3efa7449d2f'


def literals(code, names):
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(code).body
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in names}


def once(code,old,new):
    if code.count(old)!=1:raise ValueError('Source anchor changed: '+old[:120])
    return code.replace(old,new,1)


def numbers(code, geometry=False):
    # Change numeric patch/grid literals, never digits inside hashes or learning rates.
    if geometry:code=code.replace('13/14','6/7')
    changes={'196':'49','197':'50','392':'98'}
    if geometry:changes['14']='7'
    ts=[]
    for t in tokenize.generate_tokens(io.StringIO(code).readline):
        if t.type==tokenize.NUMBER and t.string in changes:t=t._replace(string=changes[t.string])
        ts.append(t)
    return tokenize.untokenize(ts)


def parent_sources(arm):
    baseline=json.loads(BASE.read_text(encoding='utf-8'))
    setup=''.join(baseline['cells'][1]['source'])
    v=literals(setup,{'SOURCE_PAYLOADS','SOURCE_ORIGINS','REVISION'})
    if v['REVISION']!=REVISION:raise ValueError('Changed recipe revision')
    payload=dict(v['SOURCE_PAYLOADS']);origins=dict(v['SOURCE_ORIGINS'])
    if arm=='full':
        full=json.loads(FULL.read_text(encoding='utf-8'))
        x=literals(''.join(full['cells'][1]['source']),{'SEED_SOURCES'})['SEED_SOURCES']
        payload.update(x)
        for n in x:origins[n]={'source':'Full historical seed-aware FP32 runner','parent_notebook':str(FULL.relative_to(ROOT))}
    return baseline,setup,payload,origins


def build(arm, version=''):
    nb,setup,payload,origins=parent_sources(arm)
    method=f'visual_b32_text_b16_{arm}_xe10_v1'
    status=f'B32_{arm.upper()}_XE10_COMPLETE'
    before=dict(payload)
    for name,code in list(payload.items()):
        if name.endswith('.py'):payload[name]=numbers(code,geometry=name in ('semantic_data.py','test_semantic_data.py'))
    code=payload['patch_data.py'];a=code.index('def check_features(');b=code.index('\n\ndef ',a+1)
    payload['patch_data.py']=code[:a]+'''def check_features(raw):
    if raw.ndim!=3 or raw.shape[1:] not in ((49,768),(50,768)) or not np.isfinite(raw).all():
        raise ValueError('Expected finite B32 raw[B,49or50,768]')
    if raw.dtype.kind!='f':raise ValueError('Expected floating B32 features')
    patches=raw[:,1:,:] if raw.shape[1]==50 else raw
    if np.any(~np.any(patches!=0,axis=(1,2))):raise ValueError('Unwritten/all-zero B32 feature row')
    return patches.astype(np.float16)
'''+code[b:]
    payload['full_data.py']+='\n# B32 cache adapter; all caption/schedule/batch helpers above are unchanged.\nfrom b32_data import prepare, FeatureReader\n'
    payload['semantic_data.py']=payload['semantic_data.py'].replace('14x14','7x7')
    for n in ('csa_patch_model.py','visual_only_model.py'):
        payload[n]=payload[n].replace('196','49').replace('392','98')
    old_method='matched_visual_parallel3_xe10_v1' if arm=='baseline' else 'csa_structure_patch_prompt_grouped_per_caption_accelerate_v1'
    for n in ('run_csa_full.py','csa_full_runtime.py','score_csa_full.py'):
        payload[n]=payload[n].replace(old_method,method)
    payload['run_csa_full.py']=payload['run_csa_full.py'].replace("schema='clip_patch_full_xe10_v1'",f"schema='{method}'")
    if arm=='full':
        code=payload['csa_full_runtime.py']
        code=once(code,"    if not cfg.get('csa_per_caption_full') or cfg.get('semantic_strength_gate'):",
            "    if (cfg.get('method')!='"+method+"' or not cfg.get('semantic') or cfg.get('seed')!=42 or not cfg.get('csa_per_caption_full') or cfg.get('semantic_strength_gate') or cfg.get('hybrid_sharing') or cfg.get('feature_storage')):")
        code=once(code,"    context=SemanticContext(cfg['stage']);order=order_for_epoch(data,1,cfg.get('seed',42));model.eval();initial=tensor_digest(model)",
            "    from b32_guard import full_contract_guard\n    full_contract_guard(model,len(words),cfg,rank,device,out)\n    context=SemanticContext(cfg['stage']);order=order_for_epoch(data,1,cfg.get('seed',42));model.eval();initial=tensor_digest(model)")
        payload['csa_full_runtime.py']=code
        payload['score_csa_full.py']=payload['score_csa_full.py'].replace('CSA_PER_CAPTION_FULL_XE10_COMPLETE',status)
    else:
        payload['score_csa_full.py']=payload['score_csa_full.py'].replace('MATCHED_VISUAL_PARALLEL3_XE10_COMPLETE',status)
    score=payload['score_csa_full.py']
    score=once(score,'    save(path,r)',"    r['visual_cache_contract']=read(Path(cfg['output'])/'b32_cache_contract.json')\n    r['visual_model']='openai/clip-vit-base-patch32';r['text_model']='B16 unchanged' if cfg['semantic'] else 'not used';r['visual_patches']=49\n    r['limits'] += ['B32 producer uses a different declared interpolation/compute precision from old B16; not an isolated patch-size experiment.', 'Actual H5 producer revision/preprocessing not independently verified; source-code no-crop geometry assumption disclosed.']\n    save(path,r)")
    payload['score_csa_full.py']=score
    for name in ('b32_data.py','b32_guard.py','test_b32_data.py','B32_REVIEWED_CACHE.json'):
        payload[name]=(HERE/name).read_text(encoding='utf-8')
    payload['B32_PROTOCOL.md']=(HERE/'PROTOCOL.md').read_text(encoding='utf-8')
    payload['CACHE_SOURCE_PROVENANCE.json']=(HERE/'CACHE_SOURCE_PROVENANCE.json').read_text(encoding='utf-8')
    for name in ('b32_data.py','b32_guard.py','test_b32_data.py','B32_PROTOCOL.md','B32_REVIEWED_CACHE.json'):
        origins[name]={'source':'local B32 adaptation','path':str((HERE/name).relative_to(ROOT)) if (HERE/name).exists() else str(HERE.relative_to(ROOT))+'/PROTOCOL.md'}
    for name in payload:
        if name in before and payload[name]!=before[name]:origins[name]={**origins.get(name,{}),'B32_adaptation':True,'B16_parent_sha256':hashlib.sha256(before[name].encode()).hexdigest()}
    hashes={n:hashlib.sha256(c.encode()).hexdigest() for n,c in payload.items()}
    for name,code in payload.items():
        if name.endswith('.py'):compile(code,name,'exec')
    setup=setup[:setup.index('SOURCE_PAYLOADS =')]
    setup=once(setup,"VISUAL_CACHE=Path('/kaggle/input/datasets/ducanh2403/visual-cache')",'''TRAIN_VISUAL_H5=Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/train_visual_features.h5')
VALID_VISUAL_H5=Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/val_visual_features.h5')
VISUAL_CACHE=TRAIN_VISUAL_H5.parent''')
    if arm=='full':
        setup=once(setup,'SEED=42',"BANK_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-semantic-banks-v130')\nPROMPT_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-prompt-full-karpathy-v175')\nSEED=42")
    setup=setup.replace('matched_visual_parallel3_xe10_v1',method)
    setup=once(setup,"OUTPUT=Path(f'/kaggle/working/baseline_matched_parallel3_seed{SEED}_{RUN_TAG}')",f"OUTPUT=Path(f'/kaggle/working/b32_{arm}_seed{{SEED}}_{{RUN_TAG}}')")
    input_args='TRAIN_VISUAL_H5,VALID_VISUAL_H5,COCO_JSON'+(',BANK_ROOT,PROMPT_ROOT' if arm=='full' else '')
    setup=once(setup,'for p in (VISUAL_CACHE,COCO_JSON):','for p in ('+input_args+'):')
    if arm=='full':setup=once(setup,'semantic=False,',"semantic=True,bank_root=str(BANK_ROOT),prompt_root=str(PROMPT_ROOT),")
    setup=once(setup,'worker_seconds=600,',"visual_files=[str(TRAIN_VISUAL_H5),str(VALID_VISUAL_H5)],worker_seconds=600,")
    setup+='\nSOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr(hashes)+'\nSOURCE_ORIGINS = '+repr(origins)+'\n'
    run=''.join(nb['cells'][3]['source'])
    run=run.replace("    run([sys.executable,'-u',SOURCE/'test_full_data.py'],120)\n",'')
    run=run.replace("    run([sys.executable,'-u',SOURCE/'test_local_stage.py'],120)\n",'')
    run=once(run,"    run([sys.executable,'-u',SOURCE/'test_semantic_data.py'],120)","    run([sys.executable,'-u',SOURCE/'test_b32_data.py'],120)\n    run([sys.executable,'-u',SOURCE/'test_semantic_data.py'],120)")
    run=run.replace('MATCHED_VISUAL_PARALLEL3_XE10_COMPLETE',status)
    run=run.replace('MATCHED BASELINE FULL10 COMPLETE; VALID only, no TEST/SCST/rerank.',f'B32 {arm.upper()} FULL10 COMPLETE; VALID only, no TEST/SCST/rerank.')
    run=run.replace('Matched baseline imports PASS; no model instantiated',f'B32 {arm} imports PASS; no model instantiated')
    markdown=f'''# B/32 visual — {arm.upper()} — cấu hình CE cũ

**Người dùng tự chạy Kaggle: T4×2, Internet ON, Save & Run All.** Không cần Secret/API tải checkpoint. Nguồn nhúng và kiểm SHA; không tự chạy notebook.

Seed42 fresh,10epochCE,parallel decoder3/dropout.2/d512/h8/FFN2048,global32,FP32,Accelerate1.15.0/DDP,khôngsharing/AMP/compile. Cùng113287TRAIN/566747caption events mỗi epoch,177110updates; sampler42+epoch,Adam(.9,.99)/eps1e-8/clip1/warmup1epoch8e-6→1e-4 rồi cosine→1e-5. Best=maxVALIDCIDEr,earlier tie,beam5/max20. Đọc H5 trực tiếp, khôngcopyfullcache. Preflight64updates bỏ đi; mainworker khởi tạo mới.

Inputs đã điền theo user sửa Dataset: clip-vit-b32-trainval-v-features-mscoco-14 (train_visual_features.h5,val_visual_features.h5) và mscoco-2014/dataset_coco.json. CPU probe đã ghi nhận113287TRAIN/5000VALID,50×768FP16,đúngimgid,6hàngmẫu hữu hạn/khác0. H5 thiếu model_id: V3 dùng khai báoB32 của user gắn với exactpath/filebytes/shape/IDarraySHA/3rowsSHA trong sidecar nhúng. Cache khác/metadata mâu thuẫn vẫn dừng; không giả model_id lên H5 và không khẳng định encoder/revision/preprocessing đã xác minh độc lập. Không cần chạy thêm CPUprobe; GPUpreflight nằm đầu notebook.
'''+('Full còn cần csa-semantic-banks-v130 và csa-prompt-full-karpathy-v175. Giữ nguyên bank/promptB16,ROI/geometry; tính lại weights7×7.\n' if arm=='full' else 'Baseline không dùng bank/prompt. Hai nhánh decoder đều đọc cùng visual đãproject.\n')+'''
Kiểm actualheaders/model_id/IDsplit/49or50tokens trướctrain. CacheTâm lưu Karpathyimgid: ánh xạ qua dataset_coco.json sangCOCOid; không dùng nhầmhai namespace. Nếu50tokens thì bỏCLS,49thì giữ nguyên. Không mở test_visual_features.h5 hoặc chấmTEST trong notebookCE này.

Mã producerTâm6f4b194 ghi Resize224×224/BICUBIC/no crop/FP16 extraction. CacheB16 cũ khai báo bilinear/FP32 extraction: recipeTRAIN giữ nguyên nhưng producer khác, không gọi là thí nghiệm chỉ đổi patchsize. H5cũ khôngghi đủsource revision/preprocessing; geometry được ghi rõ làsource-code assumption, actualproducer chưa xác minh độc lập. NếuactualID/model/layoutkhác notebook sẽdừng để xemreview, khôngtrainbằngmapping suy đoán.

Quota báo30h; WALL_HOURS=11.5 là capmộtphiên cũ, không ETA/billing. Giữ checkpoint/optimizer/RNG/cursor vàbest mỗi500updates/cácmốc. Nếuchạmcap, giữtoànbộOutput, điềnRESUME_ROOT chínharmB32 này vàđổiRUN_TAG='run2'; khôngresumeB16/armkhác, khôngautorrestart. Hoàn tất10epoch chấmcaptionbest/endVALID:BLEU1/4,ROUGE-L,CIDEr,CHAIRs/i,recall,NLL nhưcũ; METEOR/SPICE/TEST/SCST/rerank chưađượcthực hiện.

Gửi reviewZIP khi chạy xong; giữ toàn bộ Output chứa best.bin/checkpoint.bin. Static/NumPyPASS không thay thế GPU/CUDA/DDP PASS.
'''
    for i,code in [(0,markdown),(1,setup),(3,run)]:nb['cells'][i]['source']=code.splitlines(keepends=True)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'{arm}_cell{i}','exec');c['outputs']=[];c['execution_count']=None
    suffix='_'+version if version else ''
    name=f'B32_{arm.upper()}_MATCHED_XE10_2GPU{suffix}.ipynb';target=HERE/name
    target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    manifest=dict(arm=arm,method=method,revision=REVISION,parent_baseline_sha256=hashlib.sha256(BASE.read_bytes()).hexdigest(),parent_full_sha256=hashlib.sha256(FULL.read_bytes()).hexdigest(),source_sha256=hashes,origins=origins,notebook_sha256=hashlib.sha256(target.read_bytes()).hexdigest(),models_executed=False)
    (HERE/f'{arm.upper()}{suffix}_SOURCE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(name,len(payload),'embedded source files')
    return nb,payload,before


if __name__=='__main__':
    for arm in ('baseline','full'):build(arm,version='V3')
