"""Package a CPU-only user notebook from the reviewed immutable VALID bundle."""
import ast,hashlib,json,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def build(commit):
    r=read(HERE/'CAPTURE_RESULT.json');bundle=HERE/'current_VALID_candidates.json.gz'
    assert sha(bundle)==r['bundle_sha256']
    sources={n:(HERE/n).read_text(encoding='utf-8') for n in ('score_grid.py','weight_calibration_data.py')}
    for n,s in sources.items():ast.parse(s,filename=n)
    old=read(ROOT/'experiments/rerank_component_ablation/RERANK_SEVEN_POLICIES_CE179_SCST202_CPU.ipynb')
    helper=''.join(old['cells'][2]['source']);tree=ast.parse(helper);helper=ast.get_source_segment(helper,next(x for x in tree.body if isinstance(x,ast.FunctionDef) and x.name=='run'))+'\n'
    setup='''import gzip,hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,urllib.request,tarfile,importlib.util
from pathlib import Path
WALL_HOURS=4 # CPU stop cap, not ETA; Accelerator=None.
OUTPUT=Path('/kaggle/working/current_valid179_202_weight_grid_cpu')
if OUTPUT.exists():raise RuntimeError('Preserve output; use a fresh session or output path')
OUTPUT.mkdir();SOURCE=Path(tempfile.mkdtemp(prefix='valid-grid-cpu-',dir='/tmp'));DEPS=SOURCE/'deps'
DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ['PYTHONPATH']=str(SOURCE)+os.pathsep+str(DEPS)
os.environ['OMP_NUM_THREADS']='1'
'''
    wanted=('bleu/bleu.py','bleu/bleu_scorer.py','cider/cider.py','cider/cider_scorer.py','tokenizer/ptbtokenizer.py','tokenizer/stanford-corenlp-3.4.1.jar')
    env=read(ROOT/'experiments/beam_scst_epoch2/run1_review_cache/test/environment.json')['evaluator_files']
    constants=dict(SOURCES=sources,SOURCE_SHA256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in sources.items()},BUNDLE_URL=f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/current_valid_weight_grid/current_VALID_candidates.json.gz',BUNDLE_BYTES=bundle.stat().st_size,BUNDLE_SHA=r['bundle_sha256'],RAW_SHA=r['raw_sha256'],EVALUATOR_SHA={k:env[k] for k in wanted})
    setup+=''.join(k+'='+repr(v)+'\n' for k,v in constants.items())
    execute='''complete=False
try:
    for name,code in SOURCES.items():
        raw=code.encode();assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA256[name]
        (SOURCE/name).write_bytes(raw)
    folder=OUTPUT/'source';folder.mkdir()
    for name,code in SOURCES.items():(folder/name).write_text(code,encoding='utf-8')
    print('Downloading reviewed VALID bundle; no Kaggle API, models or GPU.',flush=True)
    with urllib.request.urlopen(BUNDLE_URL,timeout=120) as response:packed=response.read(BUNDLE_BYTES+1)
    if len(packed)!=BUNDLE_BYTES or hashlib.sha256(packed).hexdigest()!=BUNDLE_SHA:raise ValueError('Changed candidate bundle')
    if hashlib.sha256(gzip.decompress(packed)).hexdigest()!=RAW_SHA:raise ValueError('Changed uncompressed bundle')
    BUNDLE=OUTPUT/'VALID_CANDIDATES.json.gz';BUNDLE.write_bytes(packed)
    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(bundle_url=BUNDLE_URL,bundle_sha256=BUNDLE_SHA,raw_sha256=RAW_SHA,source_sha256=SOURCE_SHA256),indent=2))
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    assets=OUTPUT/'assets';assets.mkdir()
    def fetch(url,path,expected):
        with urllib.request.urlopen(url,timeout=180) as response:raw=response.read()
        if hashlib.sha256(raw).hexdigest()!=expected:raise ValueError('Changed pinned asset '+path.name)
        path.write_bytes(raw)
    jre=assets/'java8.tar.gz'
    fetch('https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u472-b08/OpenJDK8U-jre_x64_linux_hotspot_8u472b08.tar.gz',jre,'6f7fb5fd640a0fd00837344b0920cbc4b9b9284b50e66f33789e3b250446a16e')
    with tarfile.open(jre) as t:t.extractall(assets/'jre',filter='data')
    java=list((assets/'jre').rglob('bin/java'))
    if len(java)!=1:raise ValueError('Missing Java8')
    os.environ['PATH']=str(java[0].parent)+os.pathsep+os.environ['PATH']
    base='https://raw.githubusercontent.com/Maxlinn/CHAIR-metric-standalone/4087a26211aa2339b9a76307cb8f0321ef691d0a/'
    fetch(base+'chair.py',SOURCE/'chair.py','98728cd2b7fb8b97420b5f3bf14789dcad1d7d980de9c089b82856217387770d')
    CACHE=SOURCE/'chair.pkl';fetch(base+'chair.pkl',CACHE,'73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3')
    verifier=SOURCE/'verify_environment.py'
    verifier.write_text("import importlib.util,hashlib,json;from pathlib import Path;from importlib.metadata import version;assert version('pycocoevalcap')=='1.2';package=Path(importlib.util.find_spec('pycocoevalcap.tokenizer.ptbtokenizer').origin).parent.parent;expected="+repr(EVALUATOR_SHA)+";actual={k:hashlib.sha256((package/k).read_bytes()).hexdigest() for k in expected};assert actual==expected;print('Evaluator source/JAR SHA PASS');Path("+repr(str(OUTPUT/'environment.json'))+").write_text(json.dumps(actual,indent=2))")
    run([sys.executable,verifier],90)
    run([sys.executable,'-u',SOURCE/'score_grid.py','--bundle',BUNDLE,'--sha256',BUNDLE_SHA,'--chair-cache',CACHE,'--output',OUTPUT/'sweep'],13000)
    complete=json.loads((OUTPUT/'sweep/result.json').read_text())['status']=='CURRENT_VALID_WEIGHT_SWEEP_COMPLETE'
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,models_run=False,training=False,test_used=False)))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.py','.txt','.log','.gz') and 'assets' not in p.parts:z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW:',review,flush=True)
    print('COMPLETE' if complete else 'INCOMPLETE — preserve entire output; no automatic retry.',flush=True)
'''
    header='# Quét66 trọng số VALID — CE179 / SCST202 — CPU\n\nAccelerator=None, Internet ON. Không Dataset, Secret, checkpoint, ảnh hoặc GPU. Bundle vừa kiểm từ capture:5.000ảnh×5ứngviên mỗi checkpoint, tải tự động từ commit và kiểm SHA.\n\nTUNE2000: giữ CIDEr/recall không giảm, CHAIRs/i không tăng ở từng checkpoint; chọn meanCIDEr cao nhất trong66bộ đạt điều kiện. Khóa trước CHECK3000. Báo đủ132 dòng grid (66×2),6dòng CHECK (original/selected/DO), lý doD+O đạt/trượt và bestCIDEr khôngràngbuộc. Các điểm chất lượng×100, CHAIR là%. Không mặcđịnhbộ0.3/0.4/0.3thắng; không thửbộkhác sauCHECK. Đây là xác minh bổ sung sauTEST.\n\nCap4h CPU là giới hạn, không ETA. Gửi reviewZIP khi xong; nếu lỗi giữ Output. Host đã kiểmmock, chưa chạy scorer thật.\n'
    nb=dict(nbformat=4,nbformat_minor=5,metadata=old['metadata'],cells=[])
    for i,(kind,text) in enumerate([('markdown',header),('code',setup),('code',helper),('code',execute)]):
        c=dict(cell_type=kind,id='current-valid-cpu-'+str(i),metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,'cell'+str(i),'exec');c.update(outputs=[],execution_count=None)
        nb['cells'].append(c)
    target=HERE/'VALID179_202_WEIGHT_GRID_CPU.ipynb';target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8');assert target.stat().st_size<1_000_000
    delivery=Path('C:/Users/leduc/Downloads')/target.name;shutil.copy2(target,delivery)
    (HERE/'CPU_BUILD.json').write_text(json.dumps(dict(asset_commit=commit,notebook_bytes=target.stat().st_size,notebook_sha256=sha(target),download=str(delivery),bundle_sha256=r['bundle_sha256'],official_scorers_run=False),indent=2)+'\n',encoding='utf-8')
    print('CPU notebook prepared',target.stat().st_size)

if __name__=='__main__':build(sys.argv[1])
