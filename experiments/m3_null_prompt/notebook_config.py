import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,shutil
from pathlib import Path

CACHE_ROOT=Path('/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1')
COCO_JSON=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
CHECKPOINT_ROOT='' # Blank: download ONLY the exact v202 export via versioned API.
SECRET_NAMES=('codex','KAGGLE_API_TOKEN') # Names of enabled Kaggle Secrets, never paste a token here.
RUN_TAG='run1'
WALL_HOURS=2.5 # STOP cap for the whole pilot, not ETA or GPU quota usage.
OUTPUT=Path(f'/kaggle/working/m3_null_prompt_pilot500_{RUN_TAG}')
SOURCE_VERSION='ducanh3/notebook7bc83c4c76/202'
CHECKPOINT_SHA='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
for path in (CACHE_ROOT,COCO_JSON):
    if not path.exists():raise FileNotFoundError('Attach/correct input before running: '+str(path))
if OUTPUT.exists():raise RuntimeError('Preserve output; use a new RUN_TAG or session')
if not 1<=WALL_HOURS<=3:raise ValueError('Pilot cap1–3h; not a long training notebook')
if min(shutil.disk_usage('/tmp').free,shutil.disk_usage('/kaggle/working').free)<6*1024**3:
    raise RuntimeError('Need6GiB free for checkpoint/metadata/output; no full patch copy')
OUTPUT.mkdir();WORK=Path(tempfile.mkdtemp(prefix='m3-null-pilot-',dir='/tmp'))
SOURCE=WORK/'source';SOURCE.mkdir();CLI=WORK/'cli';DEPS=WORK/'deps';CHAIR=WORK/'chair'
CONFIG=WORK/'config.json';LOG=OUTPUT/'notebook.log';TOKENS=[]
PARENT_DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0')
cfg=dict(output=str(OUTPUT),checkpoint_root=CHECKPOINT_ROOT,cache_root=str(CACHE_ROOT),
         dataset_json=str(COCO_JSON),metadata_root=str(WORK/'metadata'),chair=str(CHAIR),
         evaluation_reserve_seconds=1200,worker_seconds=3600)

def write_config():
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (OUTPUT/'protocol.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')

def redact(line):
    for token in TOKENS:line=line.replace(token,'[REDACTED]')
    return line
