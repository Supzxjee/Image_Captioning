"""Check citation-only changes and package manuscript; no model execution."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
import pymupdf
from PIL import Image,ImageOps,ImageDraw
P=Path(__file__).resolve().parent
OLD=P.parent/'manuscript_vi_2026-12-09_rcpcap_v23'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(n,v):(P/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
checks=[]
def check(n,v):
    assert v,n
    checks.append(n)
s=(P/'main.tex').read_text(encoding='utf8');old=(OLD/'main.tex').read_text(encoding='utf8')
c=json.loads((P/'CHANGES.json').read_bytes())
check('v23 preserved',sha(OLD/'main.tex')==c['source_v23_sha256'])
for f in list(OLD.glob('table_*.tex'))+list((OLD/'figures').iterdir())+[OLD/'HOLM_FAMILY_SIX.json',OLD/'ZERO_TEXT_COVERAGE.json']:
    if f.is_file():check('unchanged '+f.name,sha(f)==sha(P/f.relative_to(OLD)))
for start,end in [(r'\begin{abstract}',r'\end{abstract}'),(r'\section{Phương pháp đề xuất}',r'\input{references.tex}')]:
    check('unchanged section '+start,s[s.index(start):s.index(end)]==old[old.index(start):old.index(end)])
def entries(t):
    return dict(re.findall(r'\\bibitem\{([^}]+)\}(.*?)(?=\\bibitem|\\end\{thebibliography\})',t,re.S))
refs=(P/'references.tex').read_text(encoding='utf8');prev=(OLD/'references.tex').read_text(encoding='utf8')
check('30 identical unique bibliography entries',len(entries(refs))==30 and {k:v.strip() for k,v in entries(refs).items()}=={k:v.strip() for k,v in entries(prev).items()})
for key in ['odvrcap','rgtrancnet']:
    check('two placements '+key,s.count('\\cite{'+key+'}')==2)
used={k for g in re.findall(r'\\cite\{([^}]+)\}',s) for k in g.split(',')}
check('citations resolved',used==set(entries(refs)))
log=(P/'main.log').read_text(encoding='utf8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no '+bad,bad not in log)
doc=pymupdf.open(P/'main.pdf');check('13 pages',len(doc)==13)
for i,page in enumerate(doc,1):check('render/nonblank '+str(i),len(page.get_text().strip())>100 and (P/'render'/f'final-{i:02d}.png').is_file())
for n in ['EVIDENCE_MANIFEST.json','CITATION_VERIFICATION.json','LITERATURE_COMPARISON.json']:
    v=json.loads((OLD/n).read_bytes());v.update(version=24,citation_edit='OD-VR-Cap and RGTranCNet discussed in I and II.1; publisher rechecked 2026-12-09',model_or_scorer_execution=False);save(n,v)
out=Path('C:/Users/leduc/Downloads');pdf=out/'Bai_bao_chu_thich_anh_v24.pdf';zpath=out/'Bai_bao_chu_thich_anh_v24_LaTeX.zip'
shutil.copy2(P/'main.pdf',pdf)
files=[P/n for n in ['main.tex','journal-layout.sty','references.tex','README.txt','MISSING_RESULTS.md']]+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(zpath,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(zpath) as z:
    check('zip CRC',z.testzip() is None)
    for f in files:
        if f.is_file():check('archive exact '+f.name,z.read(f.relative_to(P).as_posix())==f.read_bytes())
save('CHECKS.json',dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),visual_review='pending',model_or_scorer_execution=False))
save('DELIVERY.json',dict(version=24,files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,zpath]]))
for first in range(1,14,2):
    ims=[Image.open(P/'render'/f'final-{i:02d}.png').convert('RGB') for i in range(first,min(first+2,14))]
    canvas=Image.new('RGB',(sum(im.width for im in ims),max(im.height for im in ims)), 'gray');x=0
    for im in ims:canvas.paste(im,(x,0));x+=im.width
    canvas.save(P/'render'/f'pair-{first:02d}.png')
print('PASS',len(checks),'checks; visual review pending')
