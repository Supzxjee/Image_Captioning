"""Author a small CPU notebook with a SHA-pinned external snapshot; no scorers/models."""
import ast
import base64
import gzip
import hashlib
import json
from pathlib import Path
import sys
import tempfile

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
CACHE=ROOT/'experiments/beam_scst_epoch2/run1_review_cache'
PARENT=CACHE/'source/test'
ASSET_COMMIT='d79beac112dfd579f52fc19fa62bb40b260bce01'
ASSET_URL=f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{ASSET_COMMIT}/experiments/rerank_component_ablation/v202_candidates_snapshot.json.gz'

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(raw):return hashlib.sha256(raw).hexdigest()

def functions(code,names):
    nodes={n.name:ast.get_source_segment(code,n) for n in ast.parse(code).body if isinstance(n,ast.FunctionDef)}
    return '\n\n'.join(nodes[n] for n in names)+'\n'

def payloads():
    old=(PARENT/'score_prompt_test_extra.py').read_text(encoding='utf-8')
    constants='''import hashlib,importlib.util,json,math,os,shutil,tarfile,urllib.request,zipfile
from pathlib import Path
JRE_URL='https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u472-b08/OpenJDK8U-jre_x64_linux_hotspot_8u472b08.tar.gz'
JRE_SHA='6f7fb5fd640a0fd00837344b0920cbc4b9b9284b50e66f33789e3b250446a16e'
'''
    common=constants+functions(old,['read','sha','save','download','environment','java_path','checked_point','smoke'])
    anchor="    for suffix in ('.jar', '-models.jar'):"
    if common.count(anchor)!=1:raise ValueError('Changed environment source')
    common=common.replace(anchor,"    if sha(archive)!='c3e8f129d56cbcd9747ee6615736fb4bc023c5ea550e50465fdf3138fdb9a187':raise ValueError('Changed Stanford3.6 archive')\n"+anchor)
    src={n:(HERE/n).read_text(encoding='utf-8') for n in ('ablation_data.py','score_ablation.py','test_ablation.py')}
    src['cpu_common.py']=common
    src['saved_quality_data.py']=(PARENT/'saved_quality_data.py').read_text(encoding='utf-8')
    src['captioning/__init__.py']=''
    for n in ('object_consistency.py','multiscore_reranking.py'):src['captioning/'+n]=(PARENT/'captioning'/n).read_text(encoding='utf-8')
    return src

def snapshot():
    test=CACHE/'test';rerank=test/'rerank';files={};all_beams=[];clips=[]
    def loaded(p):
        files[str(p.relative_to(CACHE))]=digest(p.read_bytes());return read(p)
    for rank in (0,1):
        all_beams+=loaded(test/f'beams_rank{rank}.json')
        p=rerank/f'scores_rank{rank}.jsonl';raw=p.read_bytes();files[str(p.relative_to(CACHE))]=digest(raw);clips.extend(json.loads(line) for line in raw.decode().splitlines())
    beams={r['coco_id']:r for r in all_beams};clip={r['coco_id']:r for r in clips}
    detected={r['coco_id']:r['detected'] for r in loaded(rerank/'inference_inputs.json')}
    expected={p:{r['coco_id']:r['caption'] for r in loaded(rerank/(name+'_captions.json'))} for p,name in [('D','decoder_rank0'),('DCO','clip_object_fixed')]}
    refs=loaded(test/'test_references.json');result=loaded(rerank/'result.json');env=loaded(test/'environment.json')
    if result['checkpoint_sha256']!='5373f5800109e8d24d56968a222f1b9424ceb119497a8e530212f76026de37cb' or result['seed']!=43 or result['epochs_SCST']!=2:raise ValueError('Wrong source202')
    ids=set(beams)
    if len(ids)!=len(all_beams) or len(ids)!=len(clips) or len(ids)!=5000 or any(set(d)!=ids for d in (clip,detected,*expected.values())) or {r['coco_id'] for r in refs}!=ids:raise ValueError('Wrong cached cohort')
    rows=[dict(coco_id=i,candidates=[dict(caption=c['caption'],logprob=c['logprob']) for c in beams[i]['candidates']],clipscore=clip[i]['clipscore'],detected=detected[i],expected_D=expected['D'][i],expected_DCO=expected['DCO'][i],expected_DCO_rank=clip[i]['selected_rank']) for i in sorted(ids)]
    history={p:result['metrics'][name] for p,name in [('D','decoder_rank0'),('DCO','clip_object_fixed')]}
    data=dict(source_version='ducanh3/notebook7bc83c4c76/202',checkpoint_sha256=result['checkpoint_sha256'],seed=43,SCST_epochs=2,rows=rows,references=refs,historical_metrics=history,historical_environment=env,input_files_sha256=files)
    # Validate exact controls using source code only: no Torch or metric dependency imported.
    src=payloads()
    with tempfile.TemporaryDirectory(prefix='rerank-replay-') as td:
        folder=Path(td)
        for name,code in src.items():
            p=folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(code,encoding='utf-8')
        sys.path.insert(0,td)
        try:
            import ablation_data
            ablation_data.validate(data)
        finally:
            sys.path.remove(td)
            for name in list(sys.modules):
                if name=='ablation_data' or name.startswith('captioning'):del sys.modules[name]
    return data,files

def build():
    src=payloads();previous=read(HERE/'BUILD_MANIFEST.json')
    compressed=(HERE/'v202_candidates_snapshot.json.gz').read_bytes();raw=gzip.decompress(compressed)
    if digest(compressed)!=previous['compressed_sha256'] or digest(raw)!=previous['snapshot_sha256']:raise ValueError('Changed historical snapshot')
    data=json.loads(raw);origins=data['input_files_sha256']
    hashes={n:digest(c.encode()) for n,c in src.items()}
    if hashes!=previous['source_sha256']:raise ValueError('Packaging fix must not change scoring/selection sources')
    setup='''import gzip,hashlib,json,os,queue,signal,subprocess,sys,tempfile,threading,time,traceback,zipfile,urllib.request
from pathlib import Path
WALL_HOURS=4 # CPU stop cap, not ETA. Accelerator=None; Internet ON.
OUTPUT=Path('/kaggle/working/full_scst2_rerank_components_cpu_v2')
if OUTPUT.exists():raise RuntimeError('Preserve previous output; use a fresh session/output directory')
OUTPUT.mkdir();SOURCE=Path(tempfile.mkdtemp(prefix='rerank-components-cpu-',dir='/tmp'));DEPS=SOURCE/'deps'
DEADLINE=time.monotonic()+WALL_HOURS*3600
os.environ['PYTHONPATH']=str(DEPS)+os.pathsep+str(SOURCE)
os.environ['OMP_NUM_THREADS']='1'
print('CPU-only: fixed source202, no model/CLIP inference, no Dataset/Secret required.',flush=True)
'''
    setup+='SOURCES='+repr(src)+'\nSOURCE_SHA256='+repr(hashes)+'\nSNAPSHOT_URL='+repr(ASSET_URL)+'\nSNAPSHOT_COMPRESSED_BYTES='+repr(len(compressed))+'\nSNAPSHOT_SHA256='+repr(digest(raw))+'\nCOMPRESSED_SHA256='+repr(digest(compressed))+'\n'
    helper='''def fetch_snapshot():
    print('Downloading frozen snapshot:',SNAPSHOT_URL,flush=True)
    with urllib.request.urlopen(SNAPSHOT_URL,timeout=90) as response:
        packed=response.read(SNAPSHOT_COMPRESSED_BYTES+1)
    if len(packed)!=SNAPSHOT_COMPRESSED_BYTES or hashlib.sha256(packed).hexdigest()!=COMPRESSED_SHA256:raise ValueError('Changed or truncated compressed snapshot')
    raw=gzip.decompress(packed)
    if hashlib.sha256(raw).hexdigest()!=SNAPSHOT_SHA256:raise ValueError('Changed snapshot')
    print('Snapshot compressed/raw SHA PASS;',len(packed),'bytes downloaded.',flush=True)
    return raw

def run(args,timeout):
    timeout=min(timeout,DEADLINE-time.monotonic())
    if timeout<=0:raise TimeoutError('Parent CPU cap exceeded')
    print('Running:',*map(str,args),flush=True)
    process=subprocess.Popen(list(map(str,args)),cwd=SOURCE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,errors='replace',bufsize=1,start_new_session=True)
    messages=queue.Queue()
    def reader():
        try:
            for line in process.stdout:messages.put(line)
        finally:messages.put(None)
    thread=threading.Thread(target=reader,daemon=True);thread.start();began=heartbeat=time.monotonic();ended=False
    with (OUTPUT/'notebook.log').open('a',encoding='utf-8') as log:
        try:
            while not ended or process.poll() is None or not messages.empty():
                try:
                    line=messages.get(timeout=1)
                    if line is None:ended=True
                    else:print(line,end='',flush=True);log.write(line);log.flush()
                except queue.Empty:pass
                now=time.monotonic()
                if now-heartbeat>=30:print('CPU metrics active;',round(now-began),'seconds; no model inference.',flush=True);heartbeat=now
                if now-began>timeout:raise TimeoutError('Phase/CPU parent cap exceeded')
            if process.wait():raise subprocess.CalledProcessError(process.returncode,args)
        finally:
            if process.poll() is None:
                os.killpg(process.pid,signal.SIGTERM)
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait()
            thread.join(timeout=5)
'''
    execute='''complete=False
try:
    for name,code in SOURCES.items():
        raw=code.encode('utf-8');path=Path(name)
        if path.is_absolute() or '..' in path.parts or hashlib.sha256(raw).hexdigest()!=SOURCE_SHA256[name]:raise ValueError('Changed embedded source')
        for folder in (SOURCE,OUTPUT/'source'):
            p=folder/path;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(raw)
    raw=fetch_snapshot()
    SNAPSHOT=OUTPUT/'input_snapshot.json';SNAPSHOT.write_bytes(raw)
    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(source_sha256=SOURCE_SHA256,snapshot_sha256=SNAPSHOT_SHA256,compressed_sha256=COMPRESSED_SHA256,snapshot_url=SNAPSHOT_URL),indent=2))
    run([sys.executable,'-u',SOURCE/'test_ablation.py'],180)
    command=[sys.executable,'-u',SOURCE/'score_ablation.py']
    def phase(mode,seconds):run([*command,mode,'--snapshot',SNAPSHOT,'--output',OUTPUT],seconds)
    phase('prepare',1200)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab');assert nltk.word_tokenize('two dogs')==['two','dogs']"],300)
    phase('environment',2400)
    phase('smoke',600)
    phase('tokenize',600)
    phase('basic',900)
    phase('chair',3000)
    phase('meteor',1800)
    phase('spice',5400)
    phase('combine',120)
    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='SCST2_RERANK_COMPONENT_ABLATION_COMPLETE'
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,training=False,caption_inference=False,CLIP_inference=False,test_tuning=False)))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.jsonl','.py','.txt','.log','.md','.csv'):z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW:',review,flush=True);print('KEEP ENTIRE OUTPUT:',OUTPUT,flush=True)
    print('COMPLETE' if complete else 'INCOMPLETE; preserve phases/cache/logs; no automatic retry.',flush=True)
'''
    header='''# Ablation rerank — Full B16 SCST2 seed43 — CPU only

**Bản V2 sửa lỗi kernel source >1MB. Accelerator=None, Internet ON. Không cần Dataset, Secret, API, checkpoint hoặc ảnh.** Code vẫn nhúng; snapshot1,32MB tải tự động từ một commit GitHub cố định, kiểm SHA nén và giải nén. Dữ liệu giữ nguyên output ducanh3/notebook7bc83c4c76/version202. Người dùng tự chạy; không train, không chạy captioner/CLIP/detector.

So sánh D (decoder), DC (decoder+CLIP theo tỷ lệ3:4) và DCO (0.3decoder+0.4CLIP+0.3object) trên cùng5000ảnh×5beam. Giữ min–max/tie/alias/threshold gốc. Nhãn đối tượng đã cache; references chỉ dùng chấm, không dùng chọn câu/tune.

Đầu lượt: metadata/mock tests và replay chính xác câu D/DCO. Sau đó kiểm source/JAR evaluator, replay BLEU1/4,CIDEr,ROUGE,CHAIR của D/DCO và chấm đủ8metric cho DC. METEOR/SPICE của hai mốc D/DCO tái sử dụng từ kết quả đã audit; provenance ghi rõ. Đây là ablation bổ sung trên TEST đã quan sát, không phải test hoàn toàn mới.

WALL_HOURS4 là cap, không ETA. Java/Stanford/CHAIR được tải tự động và kiểm SHA; không cài lại Torch. Có CPU heartbeat mỗi30giây. Nếu lỗi, giữ entireOutput để recovery; không bấm chạy lại tự động. Gửi reviewZIP khi xong; kết quả sẽ dùng để đánh giá đóng góp từng điểm rerank. Bài hiện tại không dùng RCA.
'''
    nb=dict(nbformat=4,nbformat_minor=5,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}} ,cells=[])
    for i,(kind,code) in enumerate([('markdown',header),('code',setup),('code',helper),('code',execute)]):
        cell=dict(cell_type=kind,id=f'rerank-cpu-{i}',metadata={},source=code.splitlines(keepends=True))
        if kind=='code':compile(code,'cell'+str(i),'exec');cell.update(outputs=[],execution_count=None)
        nb['cells'].append(cell)
    target=HERE/'FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU_V2.ipynb';target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')
    kernel_bytes=sum(len(''.join(c['source']).encode('utf-8')) for c in nb['cells'])
    assert kernel_bytes<1_000_000 and target.stat().st_size<1_000_000,'Kaggle kernel size limit'
    manifest=dict(previous,notebook_sha256=digest(target.read_bytes()),notebook_bytes=target.stat().st_size,kernel_source_bytes=kernel_bytes,snapshot_url=ASSET_URL,asset_commit=ASSET_COMMIT,unchanged_scoring_selection_sources=True,unchanged_snapshot=True)
    (HERE/'BUILD_MANIFEST_V2.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('Built',target.name,'bytes',target.stat().st_size,'kernel bytes',kernel_bytes,'unchanged snapshot and scorers; no scoring')
    return src,data,nb

if __name__=='__main__':build()
