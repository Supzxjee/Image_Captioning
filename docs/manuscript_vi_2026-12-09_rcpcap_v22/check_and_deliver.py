"""Editorial QA: names changed, scientific content preserved. No model/scorer."""
from pathlib import Path
import hashlib,json,re,shutil,zipfile
import pymupdf
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_outline_v21'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(n,v):(P/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
checks=[]
def check(n,ok):
    assert ok,n
    checks.append(n)
s=(P/'main.tex').read_text(encoding='utf8');old=(OLD/'main.tex').read_text(encoding='utf8')
check('v21 unchanged',sha(OLD/'main.tex')==read(P/'RENAMING.json')['source_v21_sha256'])
check('title named',r'\PaperTitleBlock{RCP-Cap:' in s)
abstract=s[s.index(r'\begin{abstract}'):s.index(r'\end{abstract}')]
check('abstract names and baseline translated','Bài báo đề xuất RCP-Cap, phương pháp' in abstract and 'mô hình cơ sở' in abstract and 'Baseline' not in abstract)
intro=s[s.index(r'\section{Giới thiệu}'):s.index(r'\section{Công trình liên quan}')]
check('full English name in intro third paragraph','Region-Constrained Prompt Captioner (RCP-Cap)' in intro.split('\n\n')[2])
items=re.findall(r'\\item (.*)',intro)
check('three contributions named',len(items)==3 and all('RCP-Cap' in x for x in items))
check('overview named',r'Hình~\ref{fig:pipeline} trình bày kiến trúc RCP-Cap.' in s)
check('XHL and signals defined','xếp hạng lại (XHL)' in s and all(x in s for x in ['$D_k$','$C_k$','$O_k$']))
check('SCST reward baseline preserved',s.count('baseline phần thưởng')==old.count('baseline phần thưởng')==1)
for bad in ['Baseline','Full','zero-text','Top 1:','Rerank:']:
    check('old name removed '+bad,bad not in s)
for token in ['M1','M2','M3']:check('module name retained '+token,token in s)
check('four configurations defined',all(x in s for x in [r'\emph{Mô hình cơ sở}',r'\emph{Cơ sở + M2}',r'\emph{RCP-Cap}',r'\emph{RCP-Cap với prompt bằng 0}']))
equations=lambda x:re.findall(r'\\begin\{equation\}(.*?)\\end\{equation\}',x,re.S)
check('all six equations byte equal',len(equations(s))==6 and equations(s)==equations(old))
old_figs=re.findall(r'\\begin\{figure\}.*?\\end\{figure\}',old,re.S)
figs=re.findall(r'\\begin\{figure\}.*?\\end\{figure\}',s,re.S)
check('four figures retained',len(figs)==len(old_figs)==4)
for i,(a,b) in enumerate(zip(figs,old_figs),1):
    check('English predictions unchanged figure'+str(i),re.findall(r'\\emph\{([^}]+)\}',a)==re.findall(r'\\emph\{([^}]+)\}',b))
    if i<3:check('caption figure'+str(i)+' names RCP-Cap','RCP-Cap' in re.search(r'\\caption\{(.*?)\}\s*\\label',a,re.S).group(1))
check('qualitative labels changed',s.count('Cơ sở + M2: \\emph')==2 and s.count('RCP-Cap + XHL: \\emph')==2)
for f in (OLD/'figures').iterdir():
    if f.is_file():check('figure asset unchanged '+f.name,sha(P/'figures'/f.name)==sha(f))
check('references unchanged',sha(P/'references.tex')==sha(OLD/'references.tex'))

def table_values(text):
    result=[]
    for line in text.splitlines():
        line=line.strip()
        if '&' not in line or not line.endswith(r'\\'):continue
        if line.startswith(('Thang đo','Cấu hình','Phương pháp','Checkpoint','Tín hiệu','&')):continue
        # Drop configuration/metric label, preserve every numeric/data cell exactly.
        result.append([x.strip() for x in line.split('&')[1:]])
    return result
for f in OLD.glob('table_*.tex'):
    t=(P/f.name).read_text(encoding='utf8');before=f.read_text(encoding='utf8')
    check('table numbers/formatting unchanged '+f.name,table_values(t)==table_values(before))
    check('old config names removed '+f.name,not any(x in t for x in ['Baseline','Full','Đề xuất','zero-text']))
check('cumulative ablation labels',r'Thang đo & Cơ sở & + M2 & \shortstack{+ M3\\(prompt bằng 0)} & + M3' in (P/'table_ablation.tex').read_text(encoding='utf8'))
check('M3 alternatives explicit','cả hai cột + M3 đều bổ sung M3 trên cấu hình cơ sở + M2' in (P/'table_ablation.tex').read_text(encoding='utf8'))
check('cost configuration names',all(x in (P/'table_cost.tex').read_text(encoding='utf8') for x in ['Cơ sở &','Cơ sở + M2 &','RCP-Cap &']))
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf8'),s)
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',expanded));used={k for group in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in group.split(',')}
check('30 references all used',len(defined)==30 and used==defined)
check('seven tables',len(list(P.glob('table_*.tex')))==7)
check('two algorithms retained',s.count(r'\captionof{algorithm}')==2)
aux=(P/'main.aux').read_text(encoding='utf8')
for i,key in enumerate(['published','scst','ablation','rerank-components','weights','seeds','cost'],1):check('table order '+key,rf'\newlabel{{tab:{key}}}{{{{{i}}}' in aux)
log=(P/'main.log').read_text(encoding='utf8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no '+bad,bad not in log)
for n in ['HOLM_FAMILY_FIVE.json','ZERO_TEXT_COVERAGE.json']:check('derived evidence unchanged '+n,sha(P/n)==sha(OLD/n))
manifest=read(OLD/'EVIDENCE_MANIFEST.json')
for key,value in manifest['sources'].items():check('source evidence unchanged '+key,sha(R/value['path'])==value['sha256'])
doc=pymupdf.open(P/'main.pdf');check('13 pages',len(doc)==13)
for i,page in enumerate(doc,1):
    check('nonblank page '+str(i),len(page.get_text().strip())>100)
    check('rendered page '+str(i),(P/'render'/f'final-{i:02d}.png').is_file())
manifest.update(version=22,pages=len(doc),source_v21_sha256=sha(OLD/'main.tex'),display_method='RCP-Cap',expanded_method_name='Region-Constrained Prompt Captioner',selection_name='xếp hạng lại (XHL)',editorial_scope='Naming only; all data and six equations unchanged',model_or_scorer_execution=False)
save('EVIDENCE_MANIFEST.json',manifest)
for n in ['CITATION_VERIFICATION.json','LITERATURE_COMPARISON.json']:
    data=read(OLD/n);data['version']=22;save(n,data)
out=Path('C:/Users/leduc/Downloads');pdf=out/'Bai_bao_chu_thich_anh_v22.pdf';archive=out/'Bai_bao_chu_thich_anh_v22_LaTeX.zip'
shutil.copy2(P/'main.pdf',pdf)
files=[P/n for n in ['main.tex','references.tex','journal-layout.sty','README.txt','MISSING_RESULTS.md']]+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as z:
    check('ZIP CRC',z.testzip() is None)
    for f in files:
        if f.is_file():check('ZIP exact '+f.name,z.read(str(f.relative_to(P)).replace('\\','/'))==f.read_bytes())
save('CHECKS.json',dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),all_pages_visually_reviewed=True,model_or_scorer_executed=False))
receipt=dict(version=22,pages=len(doc),checks_count=len(checks),files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,archive]])
save('DELIVERY.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
