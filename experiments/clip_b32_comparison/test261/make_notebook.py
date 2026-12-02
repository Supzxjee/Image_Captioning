"""Reuse the completed matched-baseline TEST runner; change lock/model/cache only."""
import ast
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent
B32=HERE.parent
ROOT=HERE.parents[2]
NAME='B32_BASELINE_V261_TEST5000_API_2GPU.ipynb'
STATUS='B32_BASELINE_V261_TEST5000_COMPLETE'

def literals(source):
    return {n.targets[0].id:ast.literal_eval(n.value) for n in ast.parse(source).body
        if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SOURCE_PAYLOADS','SOURCE_SHA256','SOURCE_ORIGINS')}

def once(source,old,new):
    if source.count(old)!=1:raise ValueError('Source anchor changed: '+old[:100])
    return source.replace(old,new,1)

def build():
    parent=ROOT/'experiments/matched_visual_baseline/BASELINE_MATCHED_PARALLEL3_V188_TEST5000_API_2GPU.ipynb'
    nb=json.loads(parent.read_text(encoding='utf-8'));setup=''.join(nb['cells'][1]['source']);run=''.join(nb['cells'][3]['source'])
    v=literals(setup);payload=dict(v['SOURCE_PAYLOADS']);origins=dict(json.loads((parent.parent/'TEST_SOURCE_MANIFEST.json').read_text(encoding='utf-8'))['origins'])
    assert v['SOURCE_SHA256']=={n:hashlib.sha256(c.encode()).hexdigest() for n,c in payload.items()}
    original=dict(payload)
    train_nb=json.loads((B32/'B32_BASELINE_MATCHED_XE10_2GPU_V3.ipynb').read_text(encoding='utf-8'))
    train=literals(''.join(train_nb['cells'][1]['source']))['SOURCE_PAYLOADS']
    train_manifest=json.loads((B32/'BASELINE_V3_SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    for name in ('visual_only_model.py','csa_patch_model.py','bank_layers.py','semantic_patch_model.py','memory_fusion.py','patch_model.py','patch_beam.py'):
        payload[name]=train[name]
        origins[name]=dict(source='Exact B32 v261 training V3',sha256=train_manifest['source_sha256'][name])
    result=json.loads((B32/'BASELINE_V261_RESULT.json').read_text(encoding='utf-8'))
    payload['baseline_test_data.py']=(HERE/'b32_test_data.py').read_text(encoding='utf-8')
    payload['BASELINE_TRAINING_LOCK.json']=json.dumps(dict(source_version=result['source'],
        best_checkpoint_sha256=result['result']['receipts']['best_receipt.json']['sha256'],
        best_VALID_CIDEr=result['result']['metrics_by_epoch']['10']['CIDEr'],source_sha256=train_manifest['source_sha256']),indent=2)+'\n'
    payload['MATCHED_BASELINE_TEST_PROTOCOL.md']=(HERE/'PROTOCOL.md').read_text(encoding='utf-8')
    payload['test_b32_baseline_test.py']=(HERE/'test_data.py').read_text(encoding='utf-8')
    payload['run_csa_per_caption_test.py']=once(payload['run_csa_per_caption_test.py'],"status='BASELINE_MATCHED_PARALLEL3_TEST5000_COMPLETE'","status='"+STATUS+"'")
    for name in ('baseline_test_data.py','BASELINE_TRAINING_LOCK.json','MATCHED_BASELINE_TEST_PROTOCOL.md','test_b32_baseline_test.py'):
        origins[name]=dict(source='B32 TEST261 adaptation')
    hashes={n:hashlib.sha256(c.encode()).hexdigest() for n,c in payload.items()}
    for n,c in payload.items():
        if n.endswith('.py'):ast.parse(c,filename=n)
    setup=setup[:setup.index('SOURCE_PAYLOADS =')]
    setup=once(setup,"VISUAL_CACHE=Path('/kaggle/input/datasets/ducanh2403/visual-cache')", "VISUAL_H5=Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-test-v-features-mscoco-14/test_visual_features.h5')\nVISUAL_CACHE=VISUAL_H5.parent")
    setup=once(setup,'for p in (VISUAL_CACHE,COCO_JSON):','for p in (VISUAL_H5,COCO_JSON):')
    setup=once(setup,"OUTPUT=Path('/kaggle/working/baseline_matched_parallel3_v188_test5000')","OUTPUT=Path('/kaggle/working/b32_baseline_v261_test5000')")
    setup=once(setup,"SOURCE_VERSION='ducanh3/notebook7bc83c4c76/188'","SOURCE_VERSION='ducanh2403/2-vi-cai-kia-qua-nhieu/261'")
    setup=once(setup,'visual_cache=str(VISUAL_CACHE),','visual_cache=str(VISUAL_CACHE),visual_h5=str(VISUAL_H5),')
    setup+='\nSOURCE_PAYLOADS = '+repr(payload)+'\nSOURCE_SHA256 = '+repr(hashes)+'\nSOURCE_ORIGINS = '+repr(origins)+'\n'
    run=once(run,"    run([sys.executable,'-u',SOURCE/'test_test199.py'],120)","    run([sys.executable,'-u',SOURCE/'test_test199.py'],120)\n    run([sys.executable,'-u',SOURCE/'test_b32_baseline_test.py'],120)")
    run=once(run,"['status']=='BASELINE_MATCHED_PARALLEL3_TEST5000_COMPLETE'","['status']=='"+STATUS+"'")
    intro='''# Baseline B/32 v261 — TEST5000

**Người dùng chạy: T4×2, Internet ON, Save & Run All.** Chỉ gắn `vuthetam/clip-vit-b32-test-v-features-mscoco-14` và `vuthetam/mscoco-2014`. Không cần gắn Output/Dataset checkpoint hoặc TRAIN/VALID features. Bật Secret `codex` hoặc `KAGGLE_API_TOKEN` có quyền đọc v261; không dán token vào code/chat.

Tải duy nhất best.bin của `ducanh2403/2-vi-cai-kia-qua-nhieu/261`, best epoch10, SHA18822f35…; không dùng latest hoặc checkpoint khác. Giữ đúng modelB32/parallel3/dropout.2/FP32 đã train, beam5/max20/no lengthnorm/top1. Không train/SCST/rerank hoặc chọn lại checkpoint theo TEST. Lưu25000beam candidates và5000caption top1.

ĐoBLEU1/4,METEOR,ROUGE-L,CIDEr,SPICE,CHAIRs/i; kèmRecall/NLL như cũ. TESTreferences chỉ scoring/NLL sau sinh câu. H5runtime kiểm5000uniqueKarpathyimgids/50×768FP16/layout/finite/coverage, bỏCLS1lần còn49patch; missingmodel_id được ghi nguồn user-declared, không gán encoder verified. Không mở featuresTRAIN/VALID hoặc bank/prompt/detector.

WALL_HOURS=2 làcap gồmsetup/CPUmetrics,khôngETA. Nếu scorer lỗi, giữ cả Output/captions đểchấmCPU,khôngdecode/trainingautomatic. Gửi `/kaggle/working/b32_baseline_v261_test5000_review.zip`; giữtoànOutput. Local chỉ AST/NumPy/mock, chưaAPI/GPU/Java/scorerthật.

B32baseline VALID thấp hơnB16 không tự chứng minh contribution mạnh hơn. So baselineB32 vớiFullB32 cùngrecipe/cáchchấm; giữkếtquảB16,absolutequality,costvàgiớihạncapacity/mộtseed/TESTđãdùngpháttriển. KhôngtrộnFullB16vàbaselineB32thànhablation.
'''
    for index,code in ((0,intro),(1,setup),(3,run)):nb['cells'][index]['source']=code.splitlines(True)
    for i,c in enumerate(nb['cells']):
        if c['cell_type']=='code':compile(''.join(c['source']),f'cell{i}','exec');c['outputs']=[];c['execution_count']=None
    path=HERE/NAME;path.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    manifest=dict(parent_notebook=str(parent.relative_to(ROOT)),parent_sha256=hashlib.sha256(parent.read_bytes()).hexdigest(),
        source_version=result['source'],checkpoint_sha256=result['result']['receipts']['best_receipt.json']['sha256'],
        sha256=hashes,origins=origins,notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),models_or_API_executed=False)
    (HERE/'SOURCE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    return nb,payload,original

if __name__=='__main__':
    _,p,_=build();print(NAME,len(p),'sealed files; no model/API executed')
