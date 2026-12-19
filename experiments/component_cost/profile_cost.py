"""USER-RUN profiling only. No imports/execution on the author's host."""
import argparse,hashlib,json,time,os,gc,csv
from pathlib import Path
from cost_contracts import validate,prefix_lengths,summarize,sample_rows

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf8')

def main(cfg):
    import torch,numpy as np
    from torch.utils.flop_counter import FlopCounterMode
    from PIL import Image
    from importlib.metadata import version
    for package,expected in {'transformers':'4.57.1','tokenizers':'0.22.1','huggingface-hub':'0.36.2','safetensors':'0.6.2','ultralytics':'8.3.221','ultralytics-thop':'2.0.18'}.items():
        if version(package)!=expected:raise RuntimeError('Wrong isolated dependency '+package)
    validate(cfg)
    if sha(cfg['dataset_json'])!='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d':raise ValueError('Wrong frozen Karpathy metadata')
    out=Path(cfg['output']);device=torch.device('cuda',0)
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('Select Tesla T4 for table measurements')
    torch.cuda.set_device(0);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.manual_seed(42);torch.cuda.manual_seed_all(42)
    results={};protocol=dict(cfg,hardware=torch.cuda.get_device_properties(0).__str__(),torch=torch.__version__,numpy=np.__version__,transformers=version('transformers'),ultralytics=version('ultralytics'),device='cuda:0',gpu_count_used=1,
        FMA_flops=2,forward_only=True,flop_scope='Torch FlopCounterMode registered operator formulas; counted ops stored per component',
        excluded='Operators lacking formulas contribute zero. Normalization/softmax/activation/embedding lookup, sampling/top-k/NMS, preprocessing and data movement are not claimed as fully counted.',
        timing_scope='Single GPU0, FP32, eval/no_grad, CUDA synchronized wall time, preloaded inputs; no disk I/O or model download/load.')
    save(out/'cost_protocol.json',protocol)
    def progress():save(out/'partial_costs.json',results)
    def count(fn,name):
        with torch.no_grad(),FlopCounterMode(display=False) as counter:fn()
        torch.cuda.synchronize()
        total=int(counter.get_total_flops())
        if total<=0:raise ValueError('Zero FLOP count '+name)
        ops={str(module):{str(op):int(n) for op,n in counts.items()} for module,counts in counter.get_flop_counts().items()}
        save(out/(name+'_counted_ops.json'),dict(total_flops=total,ops=ops))
        return total
    # These calibrations establish units for the actual installed counter.
    x=torch.ones(8,16,device=device);y=torch.ones(16,4,device=device)
    mm=count(lambda:x@y,'calibration_mm')
    conv=torch.nn.Conv2d(3,4,3,bias=False).to(device);pixels=torch.zeros(1,3,16,16,device=device)
    cc=count(lambda:conv(pixels),'calibration_conv')
    if mm!=2*8*16*4 or cc!=2*1*4*14*14*3*3*3:raise ValueError('Counter FMA/conv calibration differs')
    save(out/'calibration.json',dict(matrix_flops=mm,conv_flops=cc,passed=True))
    del x,y,conv,pixels
    def latency(fn,warmup=None,repeats=None):
        vals=[]
        with torch.no_grad():
            for _ in range(warmup or cfg['warmup']):fn()
            torch.cuda.synchronize()
            for _ in range(repeats or cfg['repeats']):
                torch.cuda.synchronize();start=time.perf_counter();fn();torch.cuda.synchronize()
                vals.append(1000*(time.perf_counter()-start))
        return dict(summarize(vals),samples_ms=vals)
    def component(name,fn,params,learned,shape,scope):
        print('Profiling',name,flush=True)
        total=count(fn,name);timing=latency(fn)
        results[name]=dict(parameters=params,parameters_M=params/1e6,learned_in_caption_training=learned,
            flops=total,GFLOPs=total/1e9,inputs=shape,scope=scope,timing=timing)
        progress()
    def nparams(model):return sum(p.numel() for p in model.parameters())
    # Real CE checkpoint for M2. Baseline is shape-equivalent, randomly initialized.
    from bank_only_test_data import validate_checkpoint_state,CHECKPOINT_SHA
    if sha(cfg['checkpoint_root'])!=CHECKPOINT_SHA:raise ValueError('Foreign CE checkpoint')
    ck=torch.load(cfg['checkpoint_root'],map_location='cpu',weights_only=False);validate_checkpoint_state(ck)
    from bank_only_model import BankOnlyCaptioner
    from visual_only_model import VisualOnlyCaptioner
    patches=torch.zeros(1,196,768,device=device)
    for name,model,expected,weights in [
        ('baseline_captioner',VisualOnlyCaptioner(10000),29553424,'architecture-only random weights; FLOPs shape-independent'),
        ('m2_captioner',BankOnlyCaptioner(10000,ck['model']['core.nouns'],ck['model']['core.verbs']),49239288,CHECKPOINT_SHA)]:
        if name=='m2_captioner':model.load_state_dict(ck['model'],strict=True)
        if nparams(model)!=expected:raise ValueError('Captioner parameter mismatch')
        model=model.to(device).eval()
        prefixes=[torch.ones(w,t,dtype=torch.long,device=device) for w,t in prefix_lengths(cfg['width'],cfg['maximum'])]
        def fixed_maximum():
            memory=model.encode(patches,{})
            expanded=memory[:,None].expand(-1,5,-1,-1).reshape(5,*memory.shape[1:])
            # Matches the beam implementation's full-prefix neural work: 5 paths at every step.
            for prefix in prefixes:last=model.decode(expanded,prefix)
            return last
        component(name,fixed_maximum,expected,expected,'1x196x768 + 5 paths x prefix lengths1..20',
            'One memory encode +20full-prefix decoder forwards, noKVcache, noEOSearlystop, noNLL, no beam selection ops. Synthetic prefix values enforce maximum neural workload.')
        results[name]['weight_source']=weights;progress()
        del model,prefixes;gc.collect();torch.cuda.empty_cache()
    del ck,patches;gc.collect();torch.cuda.empty_cache()
    # Pin exactly the CLIP model/processor used by the reranker.
    from huggingface_hub import snapshot_download
    from transformers import CLIPModel
    clip_lock=read(Path(__file__).with_name('CLIP_LOCK.json'))
    assets=Path(snapshot_download(clip_lock['id'],revision=clip_lock['revision'],allow_patterns=list(clip_lock['files_sha256']),cache_dir=cfg['model_cache']))
    for name,digest in clip_lock['files_sha256'].items():
        if sha(assets/name)!=digest:raise ValueError('Changed CLIP asset '+name)
    save(out/'clip_assets.json',dict(**clip_lock,path=str(assets)))
    clip=CLIPModel.from_pretrained(assets,local_files_only=True,use_safetensors=False,attn_implementation='eager').float().to(device).eval()
    px=torch.zeros(1,3,224,224,device=device)
    ids=torch.ones(1,77,dtype=torch.long,device=device);ids[:,0]=49406;ids[:,-1]=49407
    mask=torch.ones_like(ids)
    vision_params=nparams(clip.vision_model)+nparams(clip.visual_projection)
    text_params=nparams(clip.text_model)+nparams(clip.text_projection)
    if vision_params!=86192640 or text_params!=63428096:raise ValueError('Unexpected B16 CLIP parameter shapes')
    component('clip_vision',lambda:clip.get_image_features(pixel_values=px),vision_params,0,'1x3x224x224','Image encoder + visual projection. Resident preprocessed tensor, no image preprocessing.')
    component('clip_text_M1',lambda:clip.get_text_features(input_ids=ids,attention_mask=mask),text_params,0,'1x77','Text encoder + projection for one prompt at max77tokens. One-time bank construction is not per-image inference.')
    text5=ids.expand(5,-1).contiguous();mask5=mask.expand(5,-1).contiguous()
    def clip_pair_work():
        import torch.nn.functional as F
        v=F.normalize(clip.get_image_features(pixel_values=px),dim=-1)
        t=F.normalize(clip.get_text_features(input_ids=text5,attention_mask=mask5),dim=-1)
        return (2.5*(v*t).sum(-1).clamp_min(0))
    component('clip_rerank',clip_pair_work,nparams(clip),0,'1image224x224 +5captions77tokens','Same CLIP weights reused; not additive unique parameters. Resident tensors, no image/text preprocessing.')
    del clip,px,ids,mask,text5,mask5;gc.collect();torch.cuda.empty_cache()
    # Same detector variant as user's cache, with an explicit benchmark weight SHA.
    from ultralytics import YOLO
    weights=Path(cfg['yolo_path']) if cfg['yolo_path'] else out/'assets'/'yolov8m.pt'
    weights.parent.mkdir(parents=True,exist_ok=True)
    if not weights.is_file():
        if cfg['yolo_path']:raise FileNotFoundError(weights)
        import urllib.request
        urllib.request.urlretrieve('https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8m.pt',weights)
    yolo=YOLO(str(weights));checkpoint_params=nparams(yolo.model)
    if not 25_000_000<checkpoint_params<27_000_000 or len(yolo.names)!=80:raise ValueError('Need YOLOv8m COCO80 checkpoint')
    save(out/'yolo_weights.json',dict(path=str(weights),sha256=sha(weights),parameters=checkpoint_params,
        original_detection_cache_SHA_verified=False,note='Original cache .pt SHA unavailable. This is a benchmark of the same stated YOLOv8m COCO variant, not byte-equivalence proof.'))
    yolo.fuse();yolo.model=yolo.model.float().to(device).eval()
    raw=torch.zeros(1,3,640,640,device=device)
    component('yolov8m_forward',lambda:yolo.model(raw),checkpoint_params,0,'1x3x640x640',
        'Fused raw network forward at640square, excludes resize/H2D/NMS/diskdecode. Parameter count is unfused checkpoint; fused count separately recorded.')
    results['yolov8m_forward']['fused_parameters']=nparams(yolo.model);progress()
    rows=sample_rows(read(cfg['dataset_json'])['images'],cfg['yolo_images'])
    root=Path(cfg['dataset_json']).parent;wanted={r['filename'] for r in rows};paths={}
    for path in root.rglob('*.jpg'):
        if path.name in wanted:
            if path.name in paths:raise ValueError('Ambiguous benchmark JPEG '+path.name)
            paths[path.name]=path
    if set(paths)!=wanted:raise ValueError('Attach MS COCO JPEGs for YOLO timing')
    import cv2
    images=[]
    for row in rows:
        p=paths[row['filename']]
        with Image.open(p) as image:rgb=np.asarray(image.convert('RGB'))
        images.append(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
    save(out/'yolo_image_subset.json',[dict(coco_id=r['cocoid'],filename=r['filename'],sha256=sha(paths[r['filename']])) for r in rows])
    opts=dict(imgsz=640,conf=.5,iou=.7,max_det=300,rect=False,half=False,device=0,verbose=False,save=False,stream=False)
    def predict(image):return yolo.predict(source=image,**opts)
    for i in range(cfg['warmup']):predict(images[i%len(images)])
    samples=[]
    for repeat in range(cfg['yolo_repeats']):
        for row,image in zip(rows,images):
            torch.cuda.synchronize();start=time.perf_counter();pred=predict(image);torch.cuda.synchronize()
            samples.append(dict(coco_id=row['cocoid'],repeat=repeat,ms=1000*(time.perf_counter()-start),boxes=len(pred[0].boxes)))
        print('YOLO repeat',repeat+1,'/',cfg['yolo_repeats'],flush=True)
        save(out/'yolo_latency_samples.json',samples)
    results['yolov8m_predict']=dict(parameters=checkpoint_params,GFLOPs=results['yolov8m_forward']['GFLOPs'],
        timing=summarize([r['ms'] for r in samples]),predict_options=opts,images=len(rows),repeats=cfg['yolo_repeats'],
        scope='Single-T4 batch1 predict with CPU image already decoded; includes letterbox/tensor conversion/H2D/forward/NMS/API overhead. Reported neural FLOPs from raw640forward, not NMS.',weights_sha256=sha(weights))
    progress()
    with (out/'cost_table.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['component','parameters_M','GFLOPs_registered_ops','mean_ms_single_T4','median_ms','p95_ms','scope'])
        for name,row in results.items():
            t=row['timing'];w.writerow([name,row['parameters']/1e6,row['GFLOPs'],t['mean_ms'],t['median_ms'],t['p95_ms'],row['scope']])
    save(out/'result.json',dict(status='M2_COMPONENT_COST_COMPLETE',components=results,protocol=protocol,training=False,caption_quality_evaluated=False,
        caveat='Registered-op neural FLOPs, explicitly scoped timings; no measured end-to-end total, original detector cache weight hash unavailable.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('config');main(read(p.parse_args().config))
