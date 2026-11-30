import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,shutil
from pathlib import Path

CHECKPOINT_ROOT='' # Blank: exact version188 API; optional intact file must match SHA.
CACHE_ROOT='/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1'
COCO_JSON=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
VISUAL_CACHE=Path('/kaggle/input/datasets/ducanh2403/visual-cache')
RESUME_ROOT='' # Optional WHOLE previous baseline-SCST output, including epoch exports.
RUN_TAG='run1'
WALL_HOURS=10 # Wall stop cap, NOT ETA or GPU-hours; user reports29GPUh.
OUTPUT=Path(f'/kaggle/working/baseline_parallel3_v188_beam_scst2_{RUN_TAG}')
SOURCE_VERSION='ducanh3/notebook7bc83c4c76/188'
CHECKPOINT_SHA='1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b'
SECRET_NAMES=('codex','KAGGLE_API_TOKEN')
for path in (Path(CACHE_ROOT),COCO_JSON,VISUAL_CACHE):
    if not path.exists():raise FileNotFoundError('Attach/correct input: '+str(path))
if OUTPUT.exists():raise RuntimeError('Preserve output; use new RUN_TAG or session')
if not 2<=WALL_HOURS<=10:raise ValueError('Reviewed wall cap2..10h')
if min(shutil.disk_usage('/tmp').free,shutil.disk_usage('/kaggle/working').free)<10*1024**3:
    raise RuntimeError('Need10GiB scratch/output space')
OUTPUT.mkdir();SOURCE=Path(tempfile.mkdtemp(prefix='baseline-beam-scst-',dir='/tmp'))
CLI=SOURCE/'cli';TOKENS=[];DEPS=SOURCE/'deps';CHAIR=SOURCE/'chair';CONFIG=SOURCE/'config.json';LOG=OUTPUT/'notebook.log'
PARENT_DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
cfg=dict(semantic=True,matched_baseline=True,output=str(OUTPUT),checkpoint_root=CHECKPOINT_ROOT,
    cache_root=CACHE_ROOT,dataset_json=str(COCO_JSON),visual_cache=str(VISUAL_CACHE),split='val',
    metadata_root=str(SOURCE/'metadata'),chair=str(CHAIR),resume_root=RESUME_ROOT,
    train_seconds=3600,worker_seconds=1800,training_runtime=str(OUTPUT/'training_runtime.json'))


def write_config():
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')


def redact(line):
    for token in TOKENS:line=line.replace(token,'[REDACTED]')
    return line
