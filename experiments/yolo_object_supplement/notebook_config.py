import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,shutil
from pathlib import Path

CACHE_ROOT=Path('/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1')
COCO_JSON=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
PROMPT_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-prompt-full-karpathy-v175')
DETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')
CHECKPOINT_ROOT='' # Blank downloads ONLY exact v202 export by API; mounted exact file/root also allowed.
SECRET_NAMES=('codex','KAGGLE_API_TOKEN') # Kaggle Secret names, never paste a token here.
RUN_TAG='run1'
WALL_HOURS=2 # Stop cap, not ETA. Frozen inference only; no training.
OUTPUT=Path(f'/kaggle/working/yolo_object_supplement_valid1000_{RUN_TAG}')
SOURCE_VERSION='ducanh3/notebook7bc83c4c76/202'
CHECKPOINT_SHA='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
for path in (CACHE_ROOT,COCO_JSON,PROMPT_ROOT,DETECTIONS):
    if not path.exists():raise FileNotFoundError('Attach/correct input: '+str(path))
if OUTPUT.exists():raise RuntimeError('Preserve output; choose a new RUN_TAG/session')
if not 1<=WALL_HOURS<=3:raise ValueError('Pilot stop cap must be1–3h')
if min(shutil.disk_usage('/tmp').free,shutil.disk_usage('/kaggle/working').free)<4*1024**3:
    raise RuntimeError('Need4GiB free for metadata/checkpoint; no patch copy')
OUTPUT.mkdir();WORK=Path(tempfile.mkdtemp(prefix='yolo-object-supplement-',dir='/tmp'))
SOURCE=WORK/'source';SOURCE.mkdir();CLI=WORK/'cli';DEPS=WORK/'deps';CHAIR=WORK/'chair'
CONFIG=WORK/'config.json';LOG=OUTPUT/'notebook.log';TOKENS=[]
PARENT_DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0')
cfg=dict(output=str(OUTPUT),cache_root=str(CACHE_ROOT),dataset_json=str(COCO_JSON),prompt_root=str(PROMPT_ROOT),
         detections=str(DETECTIONS),checkpoint_root=CHECKPOINT_ROOT,metadata_root=str(WORK/'valid_metadata'),chair=str(CHAIR))

def write_config():
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')

def redact(line):
    for token in TOKENS:line=line.replace(token,'[REDACTED]')
    return line
