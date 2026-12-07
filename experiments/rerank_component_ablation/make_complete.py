"""Build user-run notebook and export historical VALID grid, no scorers."""
import ast,csv,gzip,hashlib,json,shutil,sys
from pathlib import Path
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT))
from captioning.multiscore_reranking import rerank_multiscore
from complete_selection import choose,WEIGHTS
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

def assets():
    ce_root=ROOT/'experiments/rerank_without_object';ce=read(ce_root/'ce_v183_review_cache/rerank/result.json')
    snapshot=json.loads(gzip.decompress((ce_root/'ce179_dc_snapshot.json.gz').read_bytes()))
    det={r['coco_id']:r['detected'] for r in read(ce_root/'ce_v183_review_cache/rerank/inference_inputs.json')}
    snapshot['historical_metrics']=read(ce_root/'run1_review_cache/result.json')['metrics']
    snapshot['historical_metrics']['DCO']=ce['metrics']['clip_object_fixed']
    expected={r['coco_id']:r['caption'] for r in read(ce_root/'ce_v183_review_cache/rerank/clip_object_fixed_captions.json')}
    for r in snapshot['rows']:r['detected']=det[r['coco_id']];r['expected_DCO']=expected[r['coco_id']]
    scst=json.loads(gzip.decompress((HERE/'v202_candidates_snapshot.json.gz').read_bytes()))
    scst['historical_metrics']=read(HERE/'run_v2_review_cache/result.json')['metrics']
    stages={};checks=0
    for name,s in [('CE43',snapshot),('SCST2_43',scst)]:
        rows=[]
        for r in s['rows']:
            selected,enriched=rerank_multiscore(dict(candidates=[dict(c,clipscore=v) for c,v in zip(r['candidates'],r['clipscore'])]),r['detected'],.4,.3,1.)
            x=dict(coco_id=r['coco_id'],captions=[c['caption'] for c in r['candidates']],features=[[c['decoder_score'],c['clip_score_normalized'],c['object_score']] for c in enriched])
            assert x['captions'][choose(x,'D')]==r['expected_D']
            assert x['captions'][choose(x,'DCO')]==r['expected_DCO'];checks+=2
            for policy,w in WEIGHTS.items():
                rank=choose(x,policy)
                assert 0<=rank<5
            rows.append(x)
        assert len(rows)==5000 and len({r['coco_id'] for r in rows})==5000
        wanted=('bleu/bleu.py','bleu/bleu_scorer.py','cider/cider.py','cider/cider_scorer.py','tokenizer/ptbtokenizer.py','tokenizer/stanford-corenlp-3.4.1.jar')
        stages[name]=dict(checkpoint=s['checkpoint_sha256'],source=s['source_version'],references=s['references'],rows=rows,historical=s['historical_metrics'],evaluator_files={k:s['historical_environment']['evaluator_files'][k] for k in wanted})
    assert stages['CE43']['references']==stages['SCST2_43']['references']
    data=dict(stages=stages,scope='Frozen TEST5000; references not used in selection',origins={str(p.relative_to(ROOT)):sha(p) for p in [ce_root/'ce179_dc_snapshot.json.gz',HERE/'v202_candidates_snapshot.json.gz',ce_root/'ce_v183_review_cache/rerank/inference_inputs.json',ce_root/'run1_review_cache/result.json',HERE/'run_v2_review_cache/result.json']})
    raw=json.dumps(data,ensure_ascii=False,separators=(',',':')).encode();packed=gzip.compress(raw,mtime=0);(HERE/'complete_snapshot.json.gz').write_bytes(packed)
    save(HERE/'COMPLETE_ASSET.json',dict(compressed_sha256=hashlib.sha256(packed).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),compressed_bytes=len(packed),control_caption_checks=checks,selection_sha256=sha(ROOT/'captioning/multiscore_reranking.py'),object_score_sha256=sha(ROOT/'captioning/object_consistency.py'),inference=False,scorers=False))
    # Export real historical grid; do not relabel old CONTROL/PROMPT as CE179/SCST202.
    cache=ROOT.parent/'.review_cache/valid_weight_calibration_v1/archive_text.json';archive=read(cache)
    audit=read(ROOT/'experiments/csa_paper/valid_rerank_diagnostic/CALIBRATION_RESULT.json')
    assert archive['archive_sha256']==audit['archive_sha256']
    files=archive['files'];grid=json.loads(files['tune_grid.json']);assert len(grid)==66
    sys.path.insert(0,str(ROOT/'experiments/csa_paper'))
    from weight_calibration_data import fit,guards,ORIGINAL
    chosen=fit(grid);assert tuple(chosen['weights'])==ORIGINAL
    base=next(x['arms'] for x in grid if tuple(x['weights'])==ORIGINAL)
    with (HERE/'HISTORICAL_VALID_GRID_V190.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['source','split','arm','D','C','O','CIDEr_x100','CHAIRs_percent','CHAIRi_percent','Recall_percent','eligible_joint_guards','retained_original'])
        for x in grid:
            c,o=x['weights']
            for arm,m in x['arms'].items():w.writerow(['v190 legacy CONTROL180/PROMPT60','TUNE2000',arm,round(1-c-o,10),c,o,*[m[k]*100 for k in ('CIDEr','CHAIRs','CHAIRi','Recall')],guards(x['arms'],base),tuple(x['weights'])==ORIGINAL])
    save(HERE/'VALID_GRID_PROVENANCE.json',dict(source_version=190,archive_sha256=archive['archive_sha256'],grid_rules=66,rows=132,TUNE_images=2000,CHECK_images=3000,eligible_rules=sum(guards(x['arms'],base) for x in grid),retained_weights_D_C_O=[.3,.4,.3],scope='Legacy CONTROL180/PROMPT60, NOT current CE179 or SCST202',claim='Historical validation retained an already fixed policy; not proof of initial selection or optimality on present checkpoints',cache_sha256=sha(cache)))
    print('20000 control caption checks PASS; snapshot',len(packed),'bytes; historical132 VALID rows exported; no scores run')

def build(commit):
    manifest=read(HERE/'COMPLETE_ASSET.json')
    old=read(HERE/'FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU_V2.ipynb')
    setup=''.join(old['cells'][1]['source']).split('SOURCES=')[0]
    setup=setup.replace('full_scst2_rerank_components_cpu_v2','rerank_seven_policies_ce_scst_cpu').replace('fixed source202','CE179 and SCST202 saved candidates')
    src={n:(HERE/n).read_text(encoding='utf-8') for n in ('complete_selection.py','score_complete.py')}
    for n,s in src.items():ast.parse(s,filename=n)
    constants=dict(SOURCES=src,SOURCE_SHA256={n:hashlib.sha256(s.encode()).hexdigest() for n,s in src.items()},SNAPSHOT_URL=f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/rerank_component_ablation/complete_snapshot.json.gz',SNAPSHOT_COMPRESSED_BYTES=manifest['compressed_bytes'],SNAPSHOT_SHA256=manifest['raw_sha256'],COMPRESSED_SHA256=manifest['compressed_sha256'])
    setup+=''.join(k+'='+repr(v)+'\n' for k,v in constants.items())
    helper=''.join(old['cells'][2]['source'])
    execution='''complete=False
try:
    for name,code in SOURCES.items():
        raw=code.encode();assert hashlib.sha256(raw).hexdigest()==SOURCE_SHA256[name]
        (SOURCE/name).write_bytes(raw)
    SNAPSHOT=OUTPUT/'input_snapshot.json';SNAPSHOT.write_bytes(fetch_snapshot())
    save_source=OUTPUT/'source';save_source.mkdir()
    for name in SOURCES:(save_source/name).write_text(SOURCES[name],encoding='utf-8')
    (OUTPUT/'source_receipt.json').write_text(json.dumps(dict(snapshot_url=SNAPSHOT_URL,compressed_sha256=COMPRESSED_SHA256,raw_sha256=SNAPSHOT_SHA256,source_sha256=SOURCE_SHA256),indent=2))
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'pycocoevalcap==1.2','nltk==3.9.2','future'],600)
    run([sys.executable,'-m','pip','install','-q','--no-deps','--target',DEPS,'git+https://github.com/clips/pattern.git@af754685cca3713db0abc4f020f2e94467c19d85'],600)
    run([sys.executable,'-c',"import nltk;from pattern.en import singularize;assert singularize('umbrellas')=='umbrella';assert nltk.download('punkt');assert nltk.download('punkt_tab')"],300)
    run([sys.executable,'-u',SOURCE/'score_complete.py','--snapshot',SNAPSHOT,'--output',OUTPUT],13000)
    complete=json.loads((OUTPUT/'result.json').read_text())['status']=='SEVEN_POLICIES_COMPLETE'
except BaseException:
    (OUTPUT/'failure.txt').write_text(traceback.format_exc());raise
finally:
    (OUTPUT/'run_status.json').write_text(json.dumps(dict(complete=complete,models_run=False,training=False,test_tuning=False)))
    review=OUTPUT.with_name(OUTPUT.name+'_review.zip')
    with zipfile.ZipFile(review,'w',zipfile.ZIP_DEFLATED) as z:
        for p in OUTPUT.rglob('*'):
            if p.is_file() and p.suffix in ('.json','.csv','.py','.log','.txt'):z.write(p,str(p.relative_to(OUTPUT)))
    print('SEND REVIEW:',review,flush=True)
    print('COMPLETE' if complete else 'INCOMPLETE; preserve entire Output. No automatic retry.',flush=True)
'''
    header='# Việc 3: bảy tổ hợp rerank, CE179 và SCST202\n\nCPU / Accelerator=None, Internet ON. Không Dataset, Secret, checkpoint hoặc GPU. Dùng25.000 ứng viên đã lưu cho mỗi checkpoint. C/O/DO/CO là bốn nhánh mới; D/DC/DCO chấm lại để kiểm khớp sáu mốc lịch sử. Báo CIDEr, BLEU4, CHAIRs/i; không METEOR/SPICE. Tỷ lệ nhánh đôi giữ3:4:3 rồi chuẩn hóa phần còn lại. Không chọn trọng số bằng TEST.\n\nWALL_HOURS=4 là cap, không ETA; heartbeat30s. Giữ Output nếu lỗi. Gửi reviewZIP. Host chỉ kiểm metadata/static/selection replay, chưa chạy scorer.\n\nBảng VALID v190 được xuất riêng từ dữ liệu cũ CONTROL/PROMPT: không phải sweep của hai checkpoint này, không chứng minh lần đầu0.3/0.4/0.3 được chọn trên VALID.\n'
    cells=[]
    for i,(kind,text) in enumerate([('markdown',header),('code',setup),('code',helper),('code',execution)]):
        c=dict(cell_type=kind,id='complete-'+str(i),metadata={},source=text.splitlines(keepends=True))
        if kind=='code':compile(text,'cell'+str(i),'exec');c.update(outputs=[],execution_count=None)
        cells.append(c)
    nb=dict(nbformat=4,nbformat_minor=5,metadata=old['metadata'],cells=cells);p=HERE/'RERANK_SEVEN_POLICIES_CE179_SCST202_CPU.ipynb';save(p,nb)
    assert p.stat().st_size<1_000_000
    target=Path('C:/Users/leduc/Downloads')/p.name;shutil.copy2(p,target);assert sha(p)==sha(target)
    save(HERE/'COMPLETE_BUILD.json',dict(asset_commit=commit,notebook_bytes=p.stat().st_size,notebook_sha256=sha(p),download=str(target),source_sha256=constants['SOURCE_SHA256'],scorers_run=False,CUDA_checked=False))
    print('Built local notebook',p.stat().st_size,'bytes')

if __name__=='__main__':
    assets() if len(sys.argv)==1 else build(sys.argv[1])
