"""Metadata, source and PDF QA; package the manuscript. No models or scorers."""
from pathlib import Path
import hashlib,json,re,shutil,statistics,zipfile
import pymupdf

P=Path(__file__).resolve().parent
R=P.parents[1]
OLD=P.parent/'manuscript_vi_2026-12-09_revision_v19'
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p): return json.loads(p.read_text(encoding='utf-8'))
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
checks=[]
def check(name,valid):
    assert valid,name
    checks.append(name)

s=(P/'main.tex').read_text(encoding='utf-8')
changes=load(P/'V20_CHANGES.json')
check('v19 source unchanged',sha(OLD/'main.tex')==changes['source_v19_sha256'])
check('latest attached outline exact',sha(P/'OUTLINE_SOURCE.md')==sha(Path('C:/Users/leduc/Downloads/Dàn ý bài báo chú thích ảnh giảm ảo giác đối tượng.md')))
for bad in ['593','4.407','4.4.1: Phân tích theo','giao ảnh detector','table_overlap','valid_panel']:
    check('no removed subgroup content '+bad,bad not in s)
check('TEST exposure once',s.count('TEST đã')==1)
check('VALID retrospective once',s.count('hồi cứu')==1)
check('limits only in conclusion',s.count(r'\paragraph{Giới hạn.}')==1 and s.index(r'\paragraph{Giới hạn.}')>s.index(r'\section{Kết luận}'))
check('detector training one data sentence',s.count('train2017')==1)
check('detector exposure one conclusion statement',s.count('huấn luyện trên một phần ảnh có trong TEST')==1)
intro=s[s.index(r'\section{Giới thiệu}'):s.index(r'\section{Công trình liên quan}')]
related=s[s.index(r'\section{Công trình liên quan}'):s.index(r'\section{Phương pháp đề xuất}')]
for key in ['barraco','smallcap','vipcap','rorpcap','racap','osic','vrst']:
    check('published method in intro '+key,any(key in x.split(',') for x in re.findall(r'\\cite\{([^}]+)\}',intro)))
    check('published method in related '+key,any(key in x.split(',') for x in re.findall(r'\\cite\{([^}]+)\}',related)))
for key,n in [(r'\begin{figure}',4),(r'\begin{algorithm}',2),(r'\begin{equation}',6)]:check('structure '+key,s.count(key)==n)
tables=['published','scst','ablation','rerank','weights','seeds','cost']
check('exact seven table files',set(x.name for x in P.glob('table_*.tex'))=={f'table_{x}.tex' for x in tables})
aux=(P/'main.aux').read_text(encoding='utf-8')
for n,key in enumerate(['published','scst','ablation','rerank-components','weights','seeds','cost'],1):
    check('table number '+key,rf'\newlabel{{tab:{key}}}{{{{{n}}}' in aux)
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf-8'),s)
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',expanded))
used={k for x in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in x.split(',')}
check('31 references all used and resolved',len(defined)==31 and defined==used)
for target in re.findall(r'\\(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}',s):check('input '+target,(P/target).is_file())
log=(P/'main.log').read_text(encoding='utf-8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no TeX '+bad,bad not in log)
check('no author names in manuscript','Lê Đức Anh' not in s and 'Nguyễn Văn Thịnh' not in s.split(r'\section{Giới thiệu}')[0])

t1=(P/'table_published.tex').read_text(encoding='utf-8')
check('Barraco two stages',t1.count('ViT-B/16~\\cite{barraco}')==2)
for row in ['2022 & – & 37,2 & 28,4 & 119,9 & 21,3','2022 & – & 38,7 & 29,2 & 132,7 & 23,0']:
    check('Barraco verified row '+row,row in t1)
check('no backbone count mislabelled trainable','86,2' not in t1)
check('RORPCap116M','RORPCap~\\cite{rorpcap} & 2025 & 116,0' in t1)
check('inference rerank extra resources explicit','Rerank dùng thêm CLIP và YOLO' in t1)
check('our years blank',all('2026' not in x for x in t1.splitlines() if x.startswith('Đề xuất')))
check('baseline architectural mismatch stated','cấu trúc Transformer của hai triển khai khác nhau' in s)
rr=load(R/'experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_RERANK_TEST_RESULT.json')
for metric,shown in [('BLEU_4','37,65'),('METEOR','29,41'),('CIDEr','124,88'),('SPICE','22,66'),('CHAIRs','3,63')]:
    val=statistics.mean(x['policies']['clip_object_fixed'][metric] for x in rr['rows'])
    check('CE rerank mean '+metric,f'{val:.2f}'.replace('.',',')==shown and shown in t1)
check('pending Baseline SCST not filled','Baseline' not in (P/'table_scst.tex').read_text(encoding='utf-8'))
check('pending baseline M2 seeds not filled',not re.search(r'^(?:Baseline|M2) &',(P/'table_seeds.tex').read_text(encoding='utf-8'),re.M))
check('FLOPs remains pending','GFLOPs chờ chạy' in (P/'table_cost.tex').read_text(encoding='utf-8'))
check('throughput convention explicit','không phải độ trễ một ảnh' in (P/'table_cost.tex').read_text(encoding='utf-8'))

old=load(OLD/'EVIDENCE_MANIFEST.json')
for key,v in old['sources'].items():check('experimental evidence unchanged '+key,sha(R/v['path'])==v['sha256'])
manifest=dict(old,version=20,date='2026-12-09',outline_sha256=sha(P/'OUTLINE_SOURCE.md'),source_v19_sha256=changes['source_v19_sha256'],model_or_scorer_execution=False)
manifest['article_scope']='All internal experiments CLIP ViT-B/16; subgroup detector table removed per latest outline; one exposure limitation retained.'
manifest['historical_evidence_note']='Source manifest retains prior audit provenance; removed subgroup results are not included in this article.'
manifest['Barraco_2022']=changes['barraco']
doc=pymupdf.open(P/'main.pdf')
check('natural 13 page article',len(doc)==13)
for i,page in enumerate(doc,1):
    check('nonblank PDF page '+str(i),len(page.get_text().strip())>100)
    check('Poppler render page '+str(i),(P/'render'/f'final-{i:02d}.png').is_file())
manifest['pages']=len(doc)
save(P/'EVIDENCE_MANIFEST.json',manifest)
lit=load(OLD/'LITERATURE_COMPARISON.json');lit['version']=20
b=changes['barraco']
lit['sources'].append(dict(key='barraco',method='Transformer + CLIP ViT-B/16',authors=['Manuele Barraco','Marcella Cornia','Silvia Cascianelli','Lorenzo Baraldi','Rita Cucchiara'],year=2022,venue='CVPR Workshops',pages='4661–4669',doi='10.1109/CVPRW56347.2022.00512',url=b['source'],table=1,pdf_page=4,download_sha256=b['pdf_sha256'],trainable_parameters_million=None,reported_backbone_parameters_million=86.2,rows=[dict(stage=k,**b[k]) for k in ['CE','SCST']],architecture=b['architecture'],discussed_in=['I','II'],verification='Primary PDF table1 text and rendered page4 checked; not exact architectural reproduction.'))
save(P/'LITERATURE_COMPARISON.json',lit)
cit=load(OLD/'CITATION_VERIFICATION.json');cit['version']=20
cit['new_entries'].append(dict(key='barraco',status='verified',primary_url=b['source'],sha256=b['pdf_sha256'],table=1,pdf_page=4,doi='10.1109/CVPRW56347.2022.00512',visual_check=True))
save(P/'CITATION_VERIFICATION.json',cit)
out=Path('C:/Users/leduc/Downloads')
pdf=out/'Bai_bao_chu_thich_anh_v20.pdf'
archive=out/'Bai_bao_chu_thich_anh_v20_LaTeX.zip'
shutil.copy2(P/'main.pdf',pdf)
members=[P/'main.tex',P/'journal-layout.sty',P/'references.tex',P/'README.txt',P/'MISSING_RESULTS.md']+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in members:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as z:
    check('ZIP CRC',z.testzip() is None)
    check('ZIP main exact',z.read('main.tex')==(P/'main.tex').read_bytes())
    for f in members:
        if f.is_file():check('ZIP member exact '+f.name,z.read(str(f.relative_to(P)).replace('\\','/'))==f.read_bytes())
save(P/'CHECKS.json',dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),all_pages_visually_reviewed=True,model_or_scorer_execution=False,flops_measured=False))
receipt=dict(version=20,pages=len(doc),checks_count=len(checks),files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,archive]])
save(P/'DELIVERY.json',receipt)
print(json.dumps(receipt,ensure_ascii=False,indent=2))
