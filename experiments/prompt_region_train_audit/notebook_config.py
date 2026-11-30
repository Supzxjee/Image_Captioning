import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,shutil
from pathlib import Path

PROMPT_ROOT=Path('/kaggle/input/datasets/ducanh2403/csa-prompt-full-karpathy-v175')
COCO_ROOT=Path('/kaggle/input/datasets/vuthetam/mscoco-2014')
COCO_JSON=COCO_ROOT/'dataset_coco.json'
ANNOTATION_SOURCE='' # Optional exact annotations_trainval2014.zip or directory containing both instances JSONs.
RUN_TAG='v1'
WALL_HOURS=1 # Stop cap, not ETA. CPU-only task; select Accelerator None.
OUTPUT=Path(f'/kaggle/working/native_prompt_region_train_audit_{RUN_TAG}')
for path in (PROMPT_ROOT,COCO_ROOT,COCO_JSON):
    if not path.exists():raise FileNotFoundError('Attach/correct input: '+str(path))
if OUTPUT.exists():raise RuntimeError('Preserve output; choose a new RUN_TAG or session')
if not .5<=WALL_HOURS<=2:raise ValueError('CPU audit cap must be0.5–2h')
OUTPUT.mkdir();WORK=Path(tempfile.mkdtemp(prefix='native-prompt-train-audit-',dir='/tmp'))
SOURCE=WORK/'source';SOURCE.mkdir();DEPS=WORK/'deps';CONFIG=WORK/'config.json';LOG=OUTPUT/'notebook.log'
PARENT_DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false')
cfg=dict(output=str(OUTPUT),prompt_root=str(PROMPT_ROOT),coco_root=str(COCO_ROOT),dataset_json=str(COCO_JSON),
         annotation_source=ANNOTATION_SOURCE,wall_seconds=int(WALL_HOURS*3600))
def redact(line):return line # No secret, authentication or private endpoint in this CPU notebook.
