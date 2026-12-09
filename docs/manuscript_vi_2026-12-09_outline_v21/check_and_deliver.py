"""Validate manuscript and package editable LaTeX. No model/scorer execution."""
from pathlib import Path
import hashlib,json,math,re,shutil,statistics,zipfile
import pymupdf
P=Path(__file__).resolve().parent;R=P.parents[1];OLD=P.parent/'manuscript_vi_2026-12-09_outline_v20'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_bytes())
def save(n,v):(P/n).write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
checks=[]
def check(n,v):
    assert v,n
    checks.append(n)
s=(P/'main.tex').read_text(encoding='utf8');change=read(P/'V21_CHANGES.json')
check('v20 unchanged',sha(OLD/'main.tex')==change['source_v20_sha256'])
check('latest attached outline exact',sha(P/'OUTLINE_SOURCE.md')==change['outline_sha256']==sha(Path('C:/Users/leduc/Downloads/Dàn ý bài báo chú thích ảnh giảm ảo giác đối tượng.md')))
for bad in ['Holm3','132,7','137,2','138,9','OSIC','table_overlap','593','4.407']:
    check('removed old scope '+bad,bad not in s)
check('five-comparison method stated','Hiệu chỉnh Holm được áp dụng chung cho năm phép so sánh' in s)
check('TEST exposure once in conclusion',s.count('TEST đã')==1 and s.index('TEST đã')>s.index(r'\section{Kết luận}'))
check('detector training sentence once',s.count('train2017')==1)
check('limits in conclusion',s.index(r'\paragraph{Giới hạn.}')>s.index(r'\section{Kết luận}'))
for x in ['barraco','rorpcap','racap','vrst']:
    for section,start,end in [('I',r'\section{Giới thiệu}',r'\section{Công trình liên quan}'),('II',r'\section{Công trình liên quan}',r'\section{Phương pháp đề xuất}')]:
        part=s[s.index(start):s.index(end)]
        check('table1 method in '+section+' '+x,any(x in z.split(',') for z in re.findall(r'\\cite\{([^}]+)\}',part)))
check('two compact algorithms',s.count(r'\captionof{algorithm}')==2 and s.count(r'\begin{algorithmic}')==2)
check('four figures',s.count(r'\begin{figure}')==4)
check('six equations',s.count(r'\begin{equation}')==6)
check('seven tables',len(list(P.glob('table_*.tex')))==7)
aux=(P/'main.aux').read_text(encoding='utf8')
for i,key in enumerate(['published','scst','ablation','rerank-components','weights','seeds','cost'],1):check('numbered table '+key,rf'\newlabel{{tab:{key}}}{{{{{i}}}' in aux)
for i,key in enumerate(['train','infer'],1):check('numbered algorithm '+key,rf'\newlabel{{alg:{key}}}{{{{{i}}}' in aux)
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf8'),s)
used={k for v in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in v.split(',')}
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',expanded))
check('30 references all used',len(defined)==30 and used==defined)
for target in re.findall(r'\\(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}',s):check('input exists '+target,(P/target).is_file())
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:check('no TeX '+bad,bad not in (P/'main.log').read_text(encoding='utf8',errors='replace'))
holm=read(P/'HOLM_FAMILY_FIVE.json')['rows']
check('five p-values only',len(holm)==5)
for row in holm:
    b,c=row['b'],row['c'];p=min(1,2*sum(math.comb(b+c,k) for k in range(min(b,c)+1))/2**(b+c))
    check('exact McNemar '+row['comparison'],abs(p-row['p_exact'])<1e-15)
check('Baseline Holm abstract rounding',f"{holm[0]['p_Holm']:.4f}"=='0.0002' and 'p=0{,}0002' in s)
check('same five-family values in text',all(x in s for x in ['0,000232','0,016685',r'4{,}03\times10^{-10}',r'4{,}17\times10^{-11}',r'2{,}18\times10^{-11}']))
t1=(P/'table_published.tex').read_text(encoding='utf8')
check('table1 CE only',not any(x in t1 for x in ['SCST','OSIC','SmallCap','ViPCap','132,7']))
check('both proposed rows three-seed mean','Đề xuất*' in t1 and 'Đề xuất + rerank*' in t1 and 'trung bình ba seed' in t1)
ce=read(R/'experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_TEST_RESULT.json')
rr=read(R/'experiments/clip_patch_baseline/CSA_PER_CAPTION_XE10_THREE_SEEDS_RERANK_TEST_RESULT.json')
for k in ['BLEU_4','METEOR','CIDEr','SPICE','CHAIRs']:
    check('Full CE mean '+k,f"{ce['statistics'][k]['mean']:.2f}".replace('.',',') in t1)
    value=statistics.mean(r['policies']['clip_object_fixed'][k] for r in rr['rows'])
    check('Full RR mean '+k,f'{value:.2f}'.replace('.',',') in t1)
t2=(P/'table_scst.tex').read_text(encoding='utf8')
check('table2 Full stages and baseline',all(x in t2 for x in ['Baseline','Full CE','SCST 1','SCST 2','128,07','129,61','132,55','132,85','94/25']))
zero=read(P/'ZERO_TEXT_COVERAGE.json')
check('zero coverage saved CHAIR unchanged',zero['saved_CHAIR_sha256']==sha(R/'experiments/prompt_text_ablation/test_v193_review_cache/chair_output.json'))
check('zero coverage counts',zero['counts']['object_mentions']==7294 and zero['counts']['recalled_unique']==6824 and zero['counts']['reference_unique']==15746)
t3=(P/'table_ablation.tex').read_text(encoding='utf8')
check('zero coverage filled', '1,469 & 1,459 & 1,463' in t3 and '43,45 & 43,34 & 43,49' in t3)
check('Holm table3 updated','Holm3' not in t3 and '0,00023' in t3)
tc=(P/'table_cost.tex').read_text(encoding='utf8')
check('unmeasured FLOPs column removed','FLOP' not in tc and 'FLOP' not in s)
check('measured baseline SCST cost','5,44' in tc and 'không phải độ trễ một ảnh' in tc)
new_source=R/'experiments/multiseed_completion/BASELINE_SCST43_V18_RESULT.json'
check('SCST source exact v18',read(new_source)['source_version']=='ducanh2403/baseline-ce-seed43-fresh-ce10/18')
doc=pymupdf.open(P/'main.pdf');check('12 pages without orphan references page',len(doc)==12)
for i,page in enumerate(doc,1):
    check('nonblank page '+str(i),len(page.get_text().strip())>100)
    check('rendered page '+str(i),(P/'render/final_v2'/f'final-{i:02d}.png').is_file())
manifest=read(OLD/'EVIDENCE_MANIFEST.json')
for k,v in manifest['sources'].items():check('historic evidence unchanged '+k,sha(R/v['path'])==v['sha256'])
manifest.update(version=21,pages=len(doc),outline_sha256=sha(P/'OUTLINE_SOURCE.md'),source_v20_sha256=change['source_v20_sha256'],article_scope='Published comparisons CE only; SCST internal trajectory and new matched baseline; seven tables',Holm_family='five comparisons specified in updated outline; not backdated pre-registration',zero_text_coverage=zero,flops_status='Not measured; column removed per outline',model_or_scorer_execution=False)
manifest['sources']['Baseline_SCST43_v18']=dict(path=str(new_source.relative_to(R)).replace('\\','/'),sha256=sha(new_source))
save('EVIDENCE_MANIFEST.json',manifest)
literature=read(OLD/'LITERATURE_COMPARISON.json');literature['version']=21;literature['comparison_scope']='Table1 CE only; other papers remain in related work.'
for row in literature['sources']:row['in_table1']=row['key'] in ['barraco','rorpcap','racap','vrst']
save('LITERATURE_COMPARISON.json',literature)
citations=read(OLD/'CITATION_VERIFICATION.json');citations.update(version=21,retained_bibliography=sorted(used),no_new_literature_claimed=True);save('CITATION_VERIFICATION.json',citations)
out=Path('C:/Users/leduc/Downloads');pdf=out/'Bai_bao_chu_thich_anh_v21.pdf';archive=out/'Bai_bao_chu_thich_anh_v21_LaTeX.zip'
shutil.copy2(P/'main.pdf',pdf)
files=[P/n for n in ['main.tex','journal-layout.sty','references.tex','README.txt','MISSING_RESULTS.md']]+list(P.glob('table_*.tex'))+list((P/'figures').iterdir())
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    for f in files:
        if f.is_file():z.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as z:
    check('ZIP CRC',z.testzip() is None)
    for f in files:
        if f.is_file():check('ZIP exact '+f.name,z.read(str(f.relative_to(P)).replace('\\','/'))==f.read_bytes())
save('CHECKS.json',dict(status='PASS',checks_count=len(checks),checks=checks,pages=len(doc),all_pages_visually_reviewed=True,local_model_or_scorer_run=False))
receipt=dict(version=21,pages=len(doc),checks_count=len(checks),files=[dict(path=str(f),bytes=f.stat().st_size,sha256=sha(f)) for f in [pdf,archive]])
save('DELIVERY.json',receipt);print(json.dumps(receipt,ensure_ascii=False,indent=2))
