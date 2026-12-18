from pathlib import Path
import ast,json,hashlib,subprocess
P=Path(__file__).resolve().parent;ROOT=P.parents[1]
read=lambda p:json.loads(p.read_bytes())
sha=lambda b:hashlib.sha256(b).hexdigest()
def literal(s,key):
 return next(ast.literal_eval(a.value) for a in ast.parse(s).body if isinstance(a,ast.Assign) and getattr(a.targets[0],'id','')==key)
parent=read(P.parent/'m2_only_beam_scst/M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_RERANK_2GPU.ipynb')
setup=''.join(parent['cells'][1]['source']);sources=literal(setup,'RERANK_PAYLOADS');common=literal(setup,'SOURCE_PAYLOADS')
for k in ['real_bank_data.py','saved_quality_data.py','patch_beam.py','score_prompt_test_extra.py','cuda_runtime_guard.py']:sources[k]=common[k]
sources['test199_data.py']="DATA_SHA='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d'\n"
sources['csa_per_caption_rerank_data.py']=sources['csa_per_caption_rerank_data.py'].replace("source = dict(read(test/'test_lock.json'), checkpoint_sha256=read(test/'pilot_checkpoint_receipt.json')['sha256'])","source = read(test/'test_lock.json')")
asset=read(P/'ASSET.json');prior=read(P.parent/'bank_only_ablation/TEST_RESULT.json')
sources['REPLAY_RECEIPTS.json']=json.dumps(dict(checkpoint_sha256=asset['checkpoint']))
sources['score_prompt_test_extra.py']=sources['score_prompt_test_extra.py'].replace("    for suffix in ('.jar', '-models.jar'):", "    if sha(archive)!='"+prior['environment']['corenlp_archive_sha256']+"':raise ValueError('Changed pinned CoreNLP archive')\n    for suffix in ('.jar', '-models.jar'):")
for k,v in sources.items():
 if k.endswith('.py'):compile(v,k,'exec')
header='''# M2 CE seed42 v245 — TEST5000 + fixed rerank
GPU T4 x2, Internet ON. Gắn hai Dataset vuthetam/mscoco-2014 (JSON và JPEG TEST) và ducanh2403/objectdetectionecache. Không cần Secret, checkpoint hoặc visual-cache.
Tái sử dụng 5 beam/ảnh của TEST v248, checkpoint CE v245 best9. D/C/O=0,3/0,4/0,3 cố định. Không train hoặc sinh lại caption.
Giữ toàn bộ Output. Gửi m2_ce245_seed42_rerank_test5000_run1_review.zip. Cap4h là giới hạn, không ETA. Nếu CPU scorer lỗi, giữ điểm CLIP/caption để chấm tiếp.
'''
config='''import hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,urllib.request,lzma,shutil
from pathlib import Path
COCO_JSON=Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
DETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')
OUTPUT=Path('/kaggle/working/m2_ce245_seed42_rerank_test5000_run1')
WALL_HOURS=4
if OUTPUT.exists():raise RuntimeError('Preserve Output; use another output or session')
for p in (COCO_JSON,DETECTIONS):
    if not p.is_file():raise FileNotFoundError('Attach input: '+str(p))
OUTPUT.mkdir()
SOURCE=Path(tempfile.mkdtemp(prefix='m2-ce-rerank-',dir='/tmp'));DEPS=SOURCE/'deps';CHAIR=OUTPUT/'chair'
DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ.update(PYTHONPATH=str(DEPS)+os.pathsep+str(SOURCE),OMP_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',USE_TF='0',USE_FLAX='0',HF_HUB_DISABLE_XET='1')
'''
config+='SOURCES='+repr(sources)+'\nHASHES='+repr({k:sha(v.encode()) for k,v in sources.items()})+'\nASSET='+repr(asset)+'\nPRIOR='+repr(prior)+'\n'
commit=subprocess.check_output(['git','rev-parse','79be249'],cwd=ROOT,text=True).strip()
config+='URL='+repr(f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/m2_ce_rerank/ce245_beams.xz')+'\n'
seven=read(P.parent/'m2_only_beam_scst/M2_SCST43_SEVEN_CPU.ipynb')
helper='def run('+''.join(seven['cells'][2]['source']).split('def run(')[1]
body=(P/'run_body.py').read_text(encoding='utf8')
cells=[]
for i,(kind,text) in enumerate([('markdown',header),('code',config),('code',helper),('code',body)]):
 c=dict(cell_type=kind,metadata={},source=text.splitlines(True),id='m2-ce-'+str(i))
 if kind=='code':
  c.update(execution_count=None,outputs=[])
  for sep in ('','\n'):compile(sep.join(c['source']),'cell','exec')
 cells.append(c)
nb=dict(nbformat=4,nbformat_minor=5,metadata=parent['metadata'],cells=cells)
raw=(json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode();assert len(raw)<1000000
NAME='M2_CE245_SEED42_TEST5000_RERANK_2GPU.ipynb'
(P/NAME).write_bytes(raw);(Path.home()/'Downloads'/NAME).write_bytes(raw)
(P/'BUILD.json').write_text(json.dumps(dict(bytes=len(raw),sha256=sha(raw),asset_commit=commit,source_sha256={k:sha(v.encode()) for k,v in sources.items()},model_run=False,scorers_run=False),indent=2))
print(NAME,len(raw))
