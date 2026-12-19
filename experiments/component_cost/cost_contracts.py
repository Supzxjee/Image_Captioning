"""Pure metadata helpers; safe to test without importing a model."""
import math,random,statistics

def validate(cfg):
    for key,expected in dict(width=5,maximum=20,vocab=10000,image_size=224,text_length=77,yolo_imgsz=640,precision='FP32').items():
        if cfg[key]!=expected:raise ValueError('Changed cost convention '+key)
    if cfg['warmup']<2 or cfg['repeats']<5 or cfg['yolo_images']<10 or cfg['yolo_repeats']<2:raise ValueError('Need warmup and repeated timing')
    return cfg

def prefix_lengths(width,maximum):
    if width!=5 or maximum!=20:raise ValueError('Expected beam5 max20')
    return [(width,t) for t in range(1,maximum+1)]

def summarize(ms):
    if not ms or any(not math.isfinite(x) or x<=0 for x in ms):raise ValueError('Invalid measured latency')
    ordered=sorted(ms)
    return dict(n=len(ms),mean_ms=statistics.fmean(ms),median_ms=statistics.median(ms),p95_ms=ordered[math.ceil(.95*len(ms))-1],minimum_ms=ordered[0],maximum_ms=ordered[-1])

def sample_rows(records,n):
    rows=sorted((r for r in records if r['split']=='test'),key=lambda r:int(r['cocoid']))
    if len(rows)!=5000 or len({r['cocoid'] for r in rows})!=5000:raise ValueError('Wrong Karpathy TEST')
    if not 10<=n<=len(rows):raise ValueError('Invalid benchmark subset size')
    return random.Random(42).sample(rows,n)
