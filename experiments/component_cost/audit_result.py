from pathlib import Path
import json,hashlib,math,statistics
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/component_cost_review'
read=lambda p:json.loads(p.read_bytes())
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(C/'result.json');a=r['components'];assert r['status']=='M2_COMPONENT_COST_COMPLETE' and read(C/'run_status.json')['complete']
cal=read(C/'calibration.json');assert cal==dict(matrix_flops=1024,conv_flops=42336,passed=True)
assert r['protocol']['width']==5 and r['protocol']['maximum']==20 and r['protocol']['gpu_count_used']==1
assert r['protocol']['precision']=='FP32' and 'T4' in r['protocol']['hardware']
receipt=read(C/'source_receipt.json')['sha256'];build=read(P/'BUILD.json')['payload_sha256']
assert receipt==build
for name,digest in receipt.items():
    if Path(name).suffix in ('.py','.json'):assert sha(C/'source'/name)==digest,name
for name,row in a.items():
 assert row['GFLOPs']>0 and row['parameters']>0
 t=row['timing'];assert all(math.isfinite(t[k]) and t[k]>0 for k in ['mean_ms','median_ms','p95_ms'])
 if name!='yolov8m_predict':
  vals=t['samples_ms'];assert len(vals)==t['n']==30
  assert abs(statistics.fmean(vals)-t['mean_ms'])<1e-9 and statistics.median(vals)==t['median_ms']
  assert sorted(vals)[math.ceil(.95*len(vals))-1]==t['p95_ms']
  ops=read(C/(name+'_counted_ops.json'));assert sum(ops['ops']['Global'].values())==ops['total_flops']==row['flops']
  assert row['GFLOPs']==row['flops']/1e9
assert [a[k]['parameters'] for k in ['baseline_captioner','m2_captioner','clip_vision','clip_text_M1','clip_rerank','yolov8m_forward']]==[29553424,49239288,86192640,63428096,149620737,25902640]
assert a['m2_captioner']['weight_source']=='3fe31a921742e841c0d3863aac9ab9f00b0cd6b46289f3cf36029ac1fa168226'
assert a['clip_rerank']['flops']==a['clip_vision']['flops']+5*a['clip_text_M1']['flops']
y=read(C/'yolo_latency_samples.json');sub=read(C/'yolo_image_subset.json');ids={x['coco_id'] for x in sub}
assert len(ids)==len(sub)==100 and len(y)==300
assert {(x['coco_id'],x['repeat']) for x in y}=={(i,j) for i in ids for j in range(3)}
vals=[x['ms'] for x in y];t=a['yolov8m_predict']['timing'];assert abs(statistics.fmean(vals)-t['mean_ms'])<1e-9 and statistics.median(vals)==t['median_ms'] and sorted(vals)[284]==t['p95_ms']
w=read(C/'yolo_weights.json');assert w['sha256']==a['yolov8m_predict']['weights_sha256']
ratio=100*(a['m2_captioner']['GFLOPs']/a['baseline_captioner']['GFLOPs']-1)
result=dict(r,ZIP_sha256=sha(Path('C:/Users/leduc/Downloads/m2_component_cost_run1_review.zip')),audit=dict(status='PASS',recipe_source_hashes=True,calibrations=True,counted_Global_sums=True,timing_samples_checked=480,YOLO_subset_images=100,YOLO_repeats=3,captioner_GFLOPs_increase_percent=ratio,host_model_execution=False),YOLO_weights=w,evaluation_version=None)
(P/'RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
print('PASS source/calibration/Global op sums/480timing samples/100YOLOimages/weights/CLIP additive FLOPs; increase',ratio)
