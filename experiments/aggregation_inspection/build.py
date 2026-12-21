from pathlib import Path
import ast,json,hashlib,shutil
P=Path(__file__).resolve().parent;R=P.parents[1]
parent=R/'experiments/component_cost/M2_CE42_COMPONENT_FLOPS_YOLO_TIMING_2GPU.ipynb'
nb=json.loads(parent.read_bytes());setup=''.join(nb['cells'][1]['source'])
payload=ast.literal_eval(next(n.value for n in ast.parse(setup).body if isinstance(n,ast.Assign) and getattr(n.targets[0],'id','')=='SOURCE_PAYLOADS'))
for n in ['cost_contracts.py','profile_cost.py','visual_only_model.py']:payload.pop(n,None)
payload['inspect_aggregation.py']=(P/'inspect_aggregation.py').read_text(encoding='utf-8')
labels=R/'baseline_final_pipeline/final_pipeline/xe/bank_words_corrected.json'
assert hashlib.sha256(labels.read_bytes()).hexdigest()=='cec76a0229f30361235a4b64e9712ac6bb2e79fc62a9241079a7af3fa95d13ac'
payload['bank_words_corrected.json']=labels.read_text(encoding='utf-8')
setup=setup.split('SOURCE_PAYLOADS = ',1)[0]
setup=setup.replace("for p in (COCO_JSON,):\n    if not p.exists():raise FileNotFoundError('Attach/correct original inputs: '+str(p))\n",'')
setup=setup.replace('m2_component_cost_run1','m2_ce42_aggregation_inspection_v2_run1')
setup=setup.replace('Need6GiB free for TEST patches/checkpoint/CPU scorer assets','Need6GiB free for checkpoint and inspection')
setup=setup.replace('YOLO_PATH = "" # Optional original yolov8m.pt, otherwise downloads official same variant.','')
setup+='SOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr({k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()})+'\n'
body=''.join(nb['cells'][3]['source'])
body=body.replace("    run([sys.executable,'-u',SOURCE/'test_test199.py'],120)\n",'')
body=body.replace("    run([sys.executable,'-u',SOURCE/'cuda_runtime_guard.py','--output',OUTPUT],60)\n",'')
a=body.index("    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,")
b=body.index('except BaseException:',a)
body=body[:a]+'''    inspect_cfg=dict(output=str(OUTPUT),checkpoint_root=str(weights))
    CONFIG.write_text(json.dumps(inspect_cfg,indent=2));(OUTPUT/'protocol.json').write_text(CONFIG.read_text())
    run([sys.executable,'-u',SOURCE/'inspect_aggregation.py',CONFIG],3600)
    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='AGGREGATION_INSPECTION_COMPLETE'
'''+body[b:]
body=body.replace("'.md','.csv')","'.md','.csv','.html')")
body=body.replace('COST PROFILING COMPLETE; no training.','AGGREGATION INSPECTION COMPLETE; CPU only, no training.')
body=body.replace('INCOMPLETE; preserve captions/logs; no automatic re-decode or retraining.','INCOMPLETE; preserve output and logs; no automatic retry.')
intro='''# Learned aggregation · M2 CE42 v245 best epoch9

Chọn **Accelerator: None (CPU)**, Internet ON. Không cần gắn Dataset ảnh/cache. Bật Kaggle Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc `ducanh2403/2-vi-cai-kia-qua-nhieu/245`. `CHECKPOINT_ROOT` để trống tải đúng best.bin qua API, hoặc điền file/root chứa đúng checkpoint đã mount; SHA được kiểm tra.

Không train, không sinh caption, không tải CLIP. Đọc bank/aggregation từ checkpoint. Xuất toàn bộ150 prototype mỗi nhánh: top10 lemma theo trọng số và theo cosine cùng không gian đã qua Wb, entropy/top10 mass/độ trùng giữa prototype. Lemma giữ đúng thứ tự bank nguồn. Không tự đặt tên chủ đề hay kết luận cải thiện caption.

V2 ghi sai số chuẩn hóa FP32 và đối chiếu từng trọng số với softmax FP64 trên cùng logits; không đổi đầu ra aggregation gốc. Nếu phiên cũ còn mở, có thể điền file best.bin đã tải vào CHECKPOINT_ROOT để không tải lại. Output V2 riêng, giữ nguyên Output lỗi V1.

Sau chạy: mở `report.html` để xem; gửi `m2_ce42_aggregation_inspection_v2_run1_review.zip`. ZIP gồm JSON/CSV/HTML/log/source. Giữ toàn bộ Output, nhất là các tensor `.pt` (không đưa vào review ZIP cho nhẹ). Giới hạn2h là cap, không phải ước tính thời gian. Host chỉ kiểm tra static/metadata/mock; chưa chạy Torch/checkpoint thật.
'''
for i,s in [(0,intro),(1,setup),(3,body)]:nb['cells'][i]['source']=s.splitlines(True)
for c in nb['cells']:
 if c['cell_type']=='code':
  c['outputs']=[];c['execution_count']=None
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
for n,v in payload.items():
 if n.endswith('.py'):compile(v,n,'exec')
assert 'cuda_runtime_guard.py' not in body
assert 'profile_cost.py' not in body
assert "for p in (COCO_JSON,)" not in setup
raw=json.dumps(nb,ensure_ascii=False,indent=1).encode();assert len(raw)<1000000
name='M2_CE42_LEARNED_AGGREGATION_INSPECT_CPU_V2.ipynb'
(P/name).write_bytes(raw);shutil.copy2(P/name,Path.home()/'Downloads'/name)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest(),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),syntax_pass=True,CPU_only=True,model_executed=False,payload_sha256={k:hashlib.sha256(v.encode()).hexdigest() for k,v in payload.items()}),indent=2))
print(name,len(raw))
