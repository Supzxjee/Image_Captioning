from pathlib import Path
import ast,json,hashlib,shutil
P=Path(__file__).resolve().parent;R=P.parents[1]
parent=R/'experiments/bank_only_ablation/M2_ONLY_BANK_ALIGNMENT_V245_TEST5000_API_2GPU.ipynb'
nb=json.loads(parent.read_bytes())
def literal(s,k):return ast.literal_eval(next(n.value for n in ast.parse(s).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')==k))
setup=''.join(nb['cells'][1]['source']);payload=literal(setup,'SOURCE_PAYLOADS')
payload['visual_only_model.py']=(R/'experiments/matched_visual_baseline/visual_only_model.py').read_text(encoding='utf8')
for name in ['cost_contracts.py','profile_cost.py']:payload[name]=(P/name).read_text(encoding='utf8')
clip=json.loads((R/'.git/m2ce245/TEST/rerank/clip_assets.json').read_bytes())
payload['CLIP_LOCK.json']=json.dumps({k:clip[k] for k in ['id','revision','files_sha256']},indent=2)
setup=setup.split('\nSOURCE_PAYLOADS = ',1)[0]
setup=setup.replace("for p in (VISUAL_CACHE,COCO_JSON):","for p in (COCO_JSON,):")
setup='\n'.join(l for l in setup.split('\n') if not l.startswith('VISUAL_CACHE='))
setup=setup.replace('visual_cache=str(VISUAL_CACHE),','')
setup=setup.replace('m2_only_bank_alignment_v245_test5000','m2_component_cost_run1')
setup=setup.replace("WALL_HOURS=2 # STOP cap including CPU metrics, not ETA or billing.","WALL_HOURS=2 # Stop cap including setup/profile, not ETA or billing.")
setup+='\nYOLO_PATH = "" # Optional original yolov8m.pt, otherwise downloads official same variant.\n'
setup+='SOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})+'\n'
body=''.join(nb['cells'][3]['source']);start=body.index("    run([sys.executable,'-u',SOURCE/'run_csa_per_caption_test.py','checkpoint_preflight'")
end=body.index('except BaseException:',start)
body=body[:start]+'''    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,
         'transformers==4.57.1','tokenizers==0.22.1','huggingface-hub==0.36.2','safetensors==0.6.2',
         'ultralytics==8.3.221','ultralytics-thop==2.0.18'],600)
    os.environ.update(PYTHONPATH=str(DEPS)+os.pathsep+str(SOURCE),USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',YOLO_AUTOINSTALL='false')
    profile_cfg=dict(output=str(OUTPUT),checkpoint_root=str(weights),dataset_json=str(COCO_JSON),
        model_cache=str(SOURCE/'hf_cache'),yolo_path=YOLO_PATH,width=5,maximum=20,vocab=10000,
        image_size=224,text_length=77,yolo_imgsz=640,precision='FP32',warmup=10,repeats=30,
        yolo_images=100,yolo_repeats=3)
    CONFIG.write_text(json.dumps(profile_cfg,indent=2));(OUTPUT/'protocol.json').write_text(CONFIG.read_text())
    run([sys.executable,'-u',SOURCE/'profile_cost.py',CONFIG],3600)
    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='M2_COMPONENT_COST_COMPLETE'
'''+body[end:]
body=body.replace('TEST COMPLETE; no training/tuning.','COST PROFILING COMPLETE; no training.')
body=body.replace("p.suffix in ('.json','.jsonl','.log','.txt','.py','.md')","p.suffix in ('.json','.jsonl','.log','.txt','.py','.md','.csv')")
intro='''# M2 CE42 · FLOPs theo thành phần và thời gian YOLOv8m

Kaggle T4×2, Internet ON, chỉ gắn Dataset `vuthetam/mscoco-2014` (dataset_coco.json + JPEG). Đo trên **GPU0 duy nhất**, không DDP. Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc `ducanh2403/2-vi-cai-kia-qua-nhieu/245`; CHECKPOINT_ROOT để trống tải exactbest9 SHA3fe31a92…, hoặc điền file/root đã gắn. Không cần visual-cache/detectioncache/promptcache vì FLOPs dùng input hình dạng cố định và YOLO đọc ảnh gốc.

Đếm neural FLOPs cho baseline architecture, M2 strict-loaded CE245, CLIP image/text/rerank, YOLOv8m. FMA=2, lưu toán tử đã đếm. Captioner encode1lần +20full-prefix decode trên5beam, khôngEOSearlystop, khôngKVcache, khôngtopk/NLL. CLIP224×224 vàtext77tokens. YOLO640square FP32, conf.5/iou.7. Dữ liệu tổng hợp chỉ dùng cố định khối lượng tính, không đánh giá caption.

YOLO đo 100TESTảnh seed42 ×3lượt, ảnh đãđọcngoàitimer. Warmup10 vàsynchronizeCUDA. Báo mean/median/p95, rawforward riêngpredict gồmpreprocess+H2D+forward+NMS. Không cộng các số này với thời gian2GPUworker trongbài. FLOPs là các phép cócôngthức trong Torchcounter, các phép khôngđượcđếm được nêu rõ. Kết quả thuộc mộtT4, FP32, batch1. Params CLIPdùngchung, không cộng trùng.

YOLO_PATH cóthể điền trọng số gốc đã tạo detectioncache. Đểtrống tảiyolov8m.pt official; SHAđượclưu nhưng khôngxácnhận byte-equivalent với cache cũ. Baseline FLOPs dùng đúng kiến trúc29.55M, khôngcần checkpoint baseline, trọng số khởi tạo đượcghi rõ.

WALL_HOURS=2 làstopcap, khôngETA. GiữtoànbộOutput khi lỗi, partial_costs.json vàcounted_ops từngthànhphần đã lưu. Gửi `m2_component_cost_run1_review.zip`. Không train. Local chỉstatic/stdmock, chưaTorch/GPU/profiler.
'''
for i,s in [(0,intro),(1,setup),(3,body)]:nb['cells'][i]['source']=s.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['execution_count']=None;c['outputs']=[]
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
for name,source in payload.items():
 if name.endswith('.py'):compile(source,name,'exec')
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb'
(P/name).write_bytes(raw);(Path.home()/'Downloads'/name).write_bytes(raw)
(P/'BUILD.json').write_text(json.dumps(dict(notebook=name,bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),model_run=False,scorer_run=False,payload_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}),indent=2)+'\n')
print(name,len(raw))
