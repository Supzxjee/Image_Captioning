import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,shutil
from pathlib import Path

CACHE_ROOT=Path('/kaggle/input/datasets/ducanh3/csa-scst-full-karpathy-cache-v1')
COCO_ROOT=Path('/kaggle/input/datasets/vuthetam/mscoco-2014')
COCO_JSON=COCO_ROOT/'dataset_coco.json'
ANNOTATION_SOURCE='' # Optional official instances archive/directory; blank finds/downloads hash-locked archive.
CHECKPOINT_ROOT='' # Blank downloads ONLY v202 pilot_checkpoint.bin through versioned Kaggle API.
SECRET_NAMES=('codex','KAGGLE_API_TOKEN') # Enable a Secret with access to ducanh3/v202. Never paste token here.
RUN_TAG='run1'
WALL_HOURS=4 # Stop cap, NOT ETA or quota billing. No training; do not change scientific constants.
OUTPUT=Path('/kaggle/working/preference_train5000_v202_'+RUN_TAG)
SOURCE_VERSION='ducanh3/notebook7bc83c4c76/202'
CHECKPOINT_SHA='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb'
for path in (CACHE_ROOT,COCO_ROOT,COCO_JSON):
    if not path.exists():raise FileNotFoundError('Attach/correct input: '+str(path))
if OUTPUT.exists():raise RuntimeError('Preserve previous output; choose a new RUN_TAG/session')
if not 1<=WALL_HOURS<=4:raise ValueError('Reviewed stop cap1–4h; not a runtime estimate')
if min(shutil.disk_usage('/tmp').free,shutil.disk_usage('/kaggle/working').free)<6*1024**3:
    raise RuntimeError('Need6GiB metadata/checkpoint scratch; no full patch copy')
OUTPUT.mkdir();WORK=Path(tempfile.mkdtemp(prefix='preference-train5000-',dir='/tmp'))
SOURCE=WORK/'source';SOURCE.mkdir();CLI=WORK/'cli';DEPS=WORK/'deps';CHAIR=OUTPUT/'scorer_assets'
CONFIG=WORK/'config.json';LOG=OUTPUT/'notebook.log';TOKENS=[]
PARENT_DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',
                  CUBLAS_WORKSPACE_CONFIG=':4096:8',USE_TF='0',USE_FLAX='0')
cfg=dict(output=str(OUTPUT),cache_root=str(CACHE_ROOT),coco_root=str(COCO_ROOT),dataset_json=str(COCO_JSON),
         annotation_source=ANNOTATION_SOURCE,checkpoint_root=CHECKPOINT_ROOT,
         metadata_root=str(WORK/'metadata'),chair=str(CHAIR),cpu_seconds=1800)

def write_config():
    CONFIG.write_text(json.dumps(cfg,indent=2),encoding='utf-8')
    (OUTPUT/'runtime_config.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8')

def redact(line):
    for token in TOKENS:line=line.replace(token,'[REDACTED]')
    return line
