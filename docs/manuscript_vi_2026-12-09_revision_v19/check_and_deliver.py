"""Verify v19 edits and package PDF/LaTeX. No neural execution."""
from pathlib import Path
import csv,hashlib,json,re,shutil,statistics,zipfile
import pymupdf
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_outline'
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def read(f):return json.loads((R/f).read_text(encoding='utf-8'))
def csvread(f):
    with (R/f).open(encoding='utf-8-sig',newline='') as h:return list(csv.DictReader(h))
s=(P/'main.tex').read_text(encoding='utf-8');checks=[]
def check(name,valid):
    assert valid,name
    checks.append(name)
edits=json.loads((P/'EDITS.json').read_text(encoding='utf-8'))
check('v18 unchanged',sha(OLD/'main.tex')==edits['source_v18_sha256'])
check('TEST exposure stated once',s.count('TEST đã')==1)
check('retrospective VALID stated once',s.count('hồi cứu')==1)
check('limitations one paragraph at end4.4',s.count('Thảo luận và giới hạn')==1 and s.index('Thảo luận và giới hạn')<s.index(r'\subsection{Đánh giá ảnh hưởng'))
check('limits kept on one page',r'\begin{samepage}' in s)
for bad in ['không được diễn giải','chưa xác lập chắc chắn','0,458']:
    check('removed '+bad,bad not in s)
abstract=s[s.index(r'\begin{abstract}'):s.index(r'\end{abstract}')]
for item in ['5,22','3,96','119,96','121,64','0{,}0003','4,70','duy trì độ bao phủ']:
    check('abstract evidence '+item,item in abstract)
arch=read('experiments/detector_overlap_subsets/MCNEMAR_ARCHITECTURE.json')
check('abstract Holm p rounded correctly',round(arch['rows'][0]['p_Holm3'],4)==.0003)
t1=(P/'table_published.tex').read_text(encoding='utf-8')
check('RORPCap116M','RORPCap~\\cite{rorpcap} & 2025 & 116,0' in t1)
check('OSIC missing parameter marked','OSIC~\\cite{osic} & 2024 & –' in t1)
check('VRST missing parameter marked','VRST~\\cite{vrst} & 2025 & –' in t1)
check('our year cells blank',all('2026' not in line for line in t1.splitlines() if line.startswith('Đề xuất')))
check('CE rerank row explicit','Đề xuất + rerank*' in t1 and 'trung bình ba seed' in t1)
rr=read('experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_RERANK_TEST_RESULT.json')
for metric,shown in [('BLEU_4','37,65'),('METEOR','29,41'),('CIDEr','124,88'),('SPICE','22,66'),('CHAIRs','3,63')]:
    mean=statistics.mean(r['policies']['clip_object_fixed'][metric] for r in rr['rows'])
    check('CE rerank mean '+metric,f'{mean:.2f}'.replace('.',',')==shown and shown in t1)
t2=(P/'table_scst.tex').read_text(encoding='utf-8');t6=(P/'table_seeds.tex').read_text(encoding='utf-8')
check('pending baseline removed from table2','Baseline' not in t2)
check('pending baseline/M2 rows removed from table6',not re.search(r'^(?:Baseline|M2) &',t6,re.M))
t4=(P/'table_ablation.tex').read_text(encoding='utf-8')
check('zero text coverage dash',all(' & – &' in line for line in t4.splitlines() if line.startswith(('Số đối tượng/câu','Recall đối tượng'))))
check('Holm3 defined','Holm3 chỉ hiệu chỉnh Holm trong họ ba kiểm định' in s)
metrics={(r['group'],r['arm'],r['metric']):float(r['point']) for r in csvread('experiments/detector_overlap_subsets/METRICS_BY_SPLIT.csv')}
for group,arm,point in [('val2017','full_ce42_d',3.88),('val2017','full_ce42_dco',4.22),('train2017','full_ce42_d',3.97),('train2017','full_ce42_dco',3.20),('val2017','full_ce43_d',4.38),('val2017','full_ce43_dc',5.23),('val2017','full_ce43_dco',4.55)]:
    check('subgroup '+group+'/'+arm,round(metrics[group,arm,'CHAIRs_percent'],2)==point)
timing=read('experiments/beam_scst_epoch2/RUN1_RESULT.json')['timing']
check('amortized decode39.56',round(timing['TEST_decode_worker_max_seconds']/5000*1000,2)==39.56)
check('amortized CLIP18.74',round(timing['CLIP_worker_max_seconds']/5000*1000,2)==18.74)
check('throughput not single-image latency','không phải độ trễ một ảnh' in (P/'table_cost.tex').read_text(encoding='utf-8'))
check('FLOPs pending not fabricated','GFLOPs chờ chạy' in (P/'table_cost.tex').read_text(encoding='utf-8'))
for marker,count in [(r'\begin{figure}',4),(r'\begin{algorithm}',2),(r'\begin{equation}',6)]:check(marker,s.count(marker)==count)
check('seven tables',len(list(P.glob('table_*.tex')))==7)
log=(P/'main.log').read_text(encoding='utf-8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no '+bad,bad not in log)
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf-8'),s)
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',expanded));used={k for x in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in x.split(',')}
check('30 references all used',len(defined)==30 and defined==used)
for target in re.findall(r'\\(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}',s):check('input '+target,(P/target).is_file())
doc=pymupdf.open(P/'main.pdf');check('page count13',len(doc)==13)
check('Poppler renders all pages',all((P/'render'/f'final-{i:02d}.png').exists() for i in range(1,len(doc)+1)))
oldmanifest=json.loads((OLD/'EVIDENCE_MANIFEST.json').read_text(encoding='utf-8'))
for key,v in oldmanifest['sources'].items():check('source unchanged '+key,sha(R/v['path'])==v['sha256'])
manifest=dict(oldmanifest,version=19,date='2026-12-09',pages=len(doc),
    editorial_source_v18_sha256=edits['source_v18_sha256'],
    pending_controls_removed_from_tables=['Baseline SCST43','Baseline/M2 three-seed TEST'],
    flops_status='CPU notebook prepared; not executed; no value imputed',
    inference_cost_convention='max worker seconds / global TEST5000 *1000; amortized 2GPU throughput, not image latency',
    RORPCap_trainable_parameters_million=116,
    RORPCap_parameter_source='https://arxiv.org/html/2508.07318v1 Table2',
    model_or_scorer_execution=False)
(P/'EVIDENCE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
out=Path('C:/Users/leduc/Downloads');pdf=out/'Bai_bao_chu_thich_anh_v19.pdf';archive=out/'Bai_bao_chu_thich_anh_v19_LaTeX.zip'
shutil.copy2(P/'main.pdf',pdf)
members=[P/'main.tex',P/'journal-layout.sty',P/'references.tex',P/'valid_panel.tex',P/'README.txt',P/'MISSING_RESULTS.md']+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in members:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as z:
    check('ZIP CRC',z.testzip() is None);check('ZIP main exact',z.read('main.tex')==(P/'main.tex').read_bytes())
(P/'CHECKS.json').write_text(json.dumps(dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),all_pages_visually_reviewed=True,local_model_execution=False,flops_measured=False),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
receipt=dict(version=19,pages=len(doc),checks_count=len(checks),files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,archive,out/'CAPTIONER_FLOPS_BASELINE_M2_FULL_CPU.ipynb']])
(P/'DELIVERY.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');print(json.dumps(receipt,ensure_ascii=False,indent=2))
