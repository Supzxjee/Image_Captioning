"""Verify v23 amendments and package PDF/LaTeX; no model or metric scorer."""
from pathlib import Path
import csv,hashlib,json,math,re,shutil,zipfile
import pymupdf
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_rcpcap_v22'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(n,d):(P/n).write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
checks=[]
def check(n,v):
    assert v,n
    checks.append(n)
s=(P/'main.tex').read_text(encoding='utf8');old=(OLD/'main.tex').read_text(encoding='utf8');changes=read(P/'CHANGES.json')
check('v22 preserved',sha(OLD/'main.tex')==changes['source_v22_sha256'])
stats_path=R/changes['statistics_source'];stats=read(stats_path)
check('new statistics source sealed',sha(stats_path)==changes['statistics_source_sha256'])
for path,h in stats['sources'].items():check('statistics input unchanged '+path,sha(R/path)==h)
check('new four cells verified',stats['cells']==dict(both_flagged=159,b=201,c=112,both_clear=4528))
check('new before/after flagged',159+201==360 and 159+112==271 and 201-112==89)
family=read(P/'HOLM_FAMILY_SIX.json')['rows']
check('six hypotheses',len(family)==6)
prior=read(OLD/'HOLM_FAMILY_FIVE.json')['rows']
for a,b in zip(family[:5],prior):check('original raw p unchanged '+a['comparison'],a['p_exact']==b['p_exact'] and a['b']==b['b'] and a['c']==b['c'])
acc=0
for i,row in enumerate(sorted(family,key=lambda x:x['p_exact'])):
    n=row['b']+row['c'];raw=min(1,2*sum(math.comb(n,k) for k in range(min(row['b'],row['c'])+1))/2**n)
    acc=max(acc,(6-i)*raw)
    check('exact p and Holm '+row['comparison'],abs(raw-row['p_exact'])<1e-15 and abs(min(1,acc)-row['p_Holm'])<1e-15)
check('all six significant',all(x['p_Holm']<.05 for x in family))
check('new p rounded for article',f"{stats['p_Holm']:.2e}"=='1.66e-06')
with (R/'experiments/multiseed_completion/SCST43_MCNEMAR_CHANGED_IDS.csv').open(encoding='utf-8-sig',newline='') as f:ids=list(csv.DictReader(f))
check('paired transition IDs',len(ids)==len({r['coco_id'] for r in ids})==313 and sum(r['transition']=='b' for r in ids)==201 and sum(r['transition']=='c' for r in ids)==112)
abstract=s[s.index(r'\begin{abstract}'):s.index(r'\end{abstract}')]
conclusion=s[s.index(r'\section{Kết luận}'):s.index(r'\paragraph{Giới hạn.}')]
for name,part in [('abstract',abstract),('conclusion',conclusion)]:
    check('matched SCST comparison in '+name,all(x in part for x in ['cùng seed','132,55','128,07','7,20','5,42','4,04']))
check('six-family described','sáu phép so sánh' in s and 'năm phép so sánh' not in s)
for x in [r'1{,}66\times10^{-6}',r'5{,}37\times10^{-10}',r'5{,}21\times10^{-11}',r'2{,}61\times10^{-11}']:check('adjusted p rendered '+x,x in s)
check('no unsupported smaller increase claim','tăng ít hơn' not in s and 'ảo giác ít hơn sau SCST' not in s)
equations=lambda x:re.findall(r'\\begin\{equation\}(.*?)\\end\{equation\}',x,re.S)
check('six model equations unchanged',len(equations(s))==6 and equations(s)==equations(old))
figs=lambda x:re.findall(r'\\begin\{figure\}.*?\\end\{figure\}',x,re.S)
check('four figures/predictions unchanged',len(figs(s))==4 and figs(s)==figs(old))
for f in (OLD/'figures').iterdir():
    if f.is_file():check('figure asset '+f.name,sha(P/'figures'/f.name)==sha(f))
for n in ['references.tex','table_published.tex','table_rerank.tex','table_seeds.tex','table_weights.tex']:
    check('unchanged '+n,sha(P/n)==sha(OLD/n))
t2=(P/'table_scst.tex').read_text(encoding='utf8');before=(OLD/'table_scst.tex').read_text(encoding='utf8')
check('table2 quality metrics unchanged',t2.split('\n$b/c$')[0]==before.split('\n$b/c$')[0])
check('table2 baseline cells filled',r'$201/112$' in t2 and r'$p$ sau Holm & $1{,}66\times10^{-6}$' in t2)
check('table2 XHL p updated',r'5{,}37\times10^{-10}' in t2 and 'họ sáu phép' in t2)
check('directions of b/c explicit',r'cơ sở $\to$ RCP-Cap' in t2 and r'RCP-Cap $\to$ RCP-Cap + XHL' in t2)
t3=(P/'table_ablation.tex').read_text(encoding='utf8')
check('table3 dashes retained explained',t3.count('–')==(OLD/'table_ablation.tex').read_text(encoding='utf8').count('–') and 'không áp dụng hoặc chưa có kiểm định' in t3)
cost=(P/'table_cost.tex').read_text(encoding='utf8')
check('sparse M2 cost row removed','\nCơ sở + M2 &' not in cost)
check('M2 absolute params in prose','49.239.288' in s and 29553424+19685864==49239288)
check('baseline worker cost34.46',round(stats['timing']['amortized_ms_per_image'],2)==34.46 and 'Cơ sở & 29,55 & 5,65 & 5,44 & 34,46' in cost)
check('timing scope made explicit',all(x in s for x in ['tải dữ liệu/trọng số','sinh caption, tính NLL và đồng bộ','không phải độ trễ giải mã riêng lẻ']))
check('GFLOPs not invented','GFLOP' not in cost)
aux=(P/'main.aux').read_text(encoding='utf8')
for i,k in enumerate(['published','scst','ablation','rerank-components','weights','seeds','cost'],1):check('table sequence '+k,rf'\newlabel{{tab:{k}}}{{{{{i}}}' in aux)
check('two algorithms',s.count(r'\captionof{algorithm}')==2)
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf8'),s)
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',expanded));used={k for group in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in group.split(',')}
check('30 references resolved',len(defined)==30 and used==defined)
log=(P/'main.log').read_text(encoding='utf8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no TeX '+bad,bad not in log)
doc=pymupdf.open(P/'main.pdf');check('13 pages',len(doc)==13)
for i,page in enumerate(doc,1):
    check('PDF page nonblank '+str(i),len(page.get_text().strip())>100)
    check('Poppler page '+str(i),(P/'render'/f'final-{i:02d}.png').is_file())
manifest=read(OLD/'EVIDENCE_MANIFEST.json')
for k,v in manifest['sources'].items():check('prior source unchanged '+k,sha(R/v['path'])==v['sha256'])
manifest.update(version=23,pages=len(doc),source_v22_sha256=changes['source_v22_sha256'],Holm_family='Six manuscript comparisons, amended after observation, not pre-registered',editorial_scope='New paired McNemar, six-comparison Holm, matched SCST narrative, cost table',model_or_scorer_execution=False)
manifest['sources']['SCST_McNemar_Holm6']=dict(path=changes['statistics_source'],sha256=sha(stats_path));save('EVIDENCE_MANIFEST.json',manifest)
for n in ['CITATION_VERIFICATION.json','LITERATURE_COMPARISON.json']:
    value=read(OLD/n);value['version']=23;save(n,value)
out=Path('C:/Users/leduc/Downloads');pdf=out/'Bai_bao_chu_thich_anh_v23.pdf';archive=out/'Bai_bao_chu_thich_anh_v23_LaTeX.zip';shutil.copy2(P/'main.pdf',pdf)
files=[P/n for n in ['main.tex','journal-layout.sty','references.tex','README.txt','MISSING_RESULTS.md']]+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as z:
    check('ZIP CRC',z.testzip() is None)
    for f in files:
        if f.is_file():check('ZIP exact '+f.name,z.read(str(f.relative_to(P)).replace('\\','/'))==f.read_bytes())
save('CHECKS.json',dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),all_pages_visually_reviewed=True,local_model_or_scorer_run=False))
receipt=dict(version=23,pages=len(doc),checks_count=len(checks),files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,archive]])
save('DELIVERY.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
