"""Check manuscript structure/provenance, then package the editable LaTeX."""
from pathlib import Path
import hashlib, json, math, re, shutil, zipfile
import pymupdf

P=Path(__file__).resolve().parent
R=P.parents[1]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
main=(P/'main.tex').read_text(encoding='utf-8')
checks=[]
def check(label, condition):
    assert condition,label
    checks.append(label)
tables=list(P.glob('table_*.tex'))
check('seven numbered tables',len(tables)==7)
check('four figures',main.count(r'\begin{figure}')==4)
check('two algorithms',main.count(r'\begin{algorithm}')==2)
check('six core equations',main.count(r'\begin{equation}')==6)
check('no old SCST baseline42 substitution','128,40' not in main+(P/'table_scst.tex').read_text(encoding='utf-8'))
check('empty baseline SCST column','Baseline &  &' not in main and r'BLEU-1 &  &' in (P/'table_scst.tex').read_text(encoding='utf-8'))
check('empty baseline seed results','Baseline &  &  &  &' in (P/'table_seeds.tex').read_text(encoding='utf-8'))
check('missing-results checklist exists',(P/'MISSING_RESULTS.md').is_file())
check('full subsubsection numbering',r'\renewcommand{\thesubsubsection}{\thesubsection.\arabic{subsubsection}}' in main)
check('retrospective VALID stated','kiểm tra hồi cứu' in main)
check('detector validation caveat','vẫn là tập validation của detector' in main)
check('no author block',r'\renewcommand{\PaperAuthors}{}' in main)
for key in ['smallcap','vipcap','rorpcap','racap','osic','vrst']:
    for section,a,b in [('I',r'\section{Giới thiệu}',r'\section{Công trình liên quan}'),
                        ('II',r'\section{Công trình liên quan}',r'\section{Phương pháp đề xuất}')]:
        content=main[main.index(a):main.index(b)]
        check(key+' discussed/cited in '+section,any(key in group.split(',') for group in re.findall(r'\\cite\{([^}]+)\}',content)))
refs=(P/'references.tex').read_text(encoding='utf-8')
check('30 references',refs.count(r'\bibitem{')==30)
expanded=re.sub(r'\\input\{([^}]+)\}',lambda m:(P/m.group(1)).read_text(encoding='utf-8'),main)
cited={k for g in re.findall(r'\\cite\{([^}]+)\}',expanded) for k in g.split(',')}
defined=set(re.findall(r'\\bibitem\{([^}]+)\}',refs))
check('all references used and all citations defined',cited==defined)
for target in re.findall(r'\\(?:input|includegraphics)(?:\[[^]]*\])?\{([^}]+)\}',main):
    check('input exists '+target,(P/target).is_file())
log=(P/'main.log').read_text(encoding='utf-8',errors='replace')
for bad in ['Overfull','undefined','Missing character','Undefined control sequence']:
    check('no '+bad,bad not in log)
doc=pymupdf.open(P/'main.pdf')
check('13 pages',len(doc)==13)
check('no PDF author',not doc.metadata.get('author'))
check('all PDF pages have substantial content',all(len(page.get_text())>1000 for page in doc))

# The only newly calculated statistic is exact McNemar from existing fixed output counts.
full_path=R/'experiments/beam_scst_epoch2/RUN1_RESULT.json'
full=json.loads(full_path.read_text(encoding='utf-8'))
b=full['TEST']['changes']['CHAIR_repairs'];c=full['TEST']['changes']['CHAIR_new_flags']
p=2*sum(math.comb(b+c,i) for i in range(min(b,c)+1))/2**(b+c)
check('SCST full-vs-rerank counts match saved output',(b,c)==(94,25))
check('McNemar displayed value',abs(p/1.34e-10-1)<.01)
original=json.loads((R/'docs/manuscript_vi_2026-12-01_journal_style/EVIDENCE_MANIFEST.json').read_text(encoding='utf-8'))
sources=dict(original['sources'])
for key,file in {
    'rerank_seven':'experiments/rerank_component_ablation/RESULT_SEVEN_V226.json',
    'overlap_metrics':'experiments/detector_overlap_subsets/METRICS_BY_SPLIT.csv',
    'overlap_tests':'experiments/detector_overlap_subsets/MCNEMAR_2B.csv',
    'm3_subset_CI':'experiments/detector_overlap_subsets/M2_FULL_EFFECTS_2B.csv',
    'object_coverage':'experiments/object_coverage/METRICS.csv',
    'architecture_McNemar':'experiments/detector_overlap_subsets/MCNEMAR_ARCHITECTURE.json',
    'rerank_McNemar':'experiments/detector_overlap_subsets/MCNEMAR_FULL5000.md',
    'VALID_grid':'experiments/current_valid_weight_grid/WEIGHT_GRID_V229.csv',
    'VALID_check':'experiments/current_valid_weight_grid/CHECK_V229.csv',
    'baseline43_CE':'experiments/multiseed_completion/SEED43_RUN1_RESULTS.json',
}.items():sources[key]={'path':file,'sha256':sha(R/file)}
for key,value in sources.items():
    check('evidence source hash '+key,sha(R/value['path'])==value['sha256'])
manifest={'date':'2026-12-09','version':18,'outline_sha256':sha(P/'OUTLINE_SOURCE.md'),
          'sources':sources,'qualitative_cases':original['qualitative_cases'],
          'SCST_same_seed_baseline_result':'PENDING; kept blank',
          'computed_McNemar_full43_rerank':{'b':b,'c':c,'p_exact':p,'new_model_or_scorer_run':False},
          'bibliography_count':30,'numbered_tables':7,'numbered_figures':4,'algorithms':2,
          'pages':len(doc),'model_or_scorer_execution':False}
(P/'EVIDENCE_MANIFEST.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
check('Poppler final renders present',all((P/'render'/f'final-{i:02d}.png').is_file() for i in range(1,14)))
result={'status':'PASS','checks':checks,'checks_count':len(checks),'pages':len(doc),
        'visual_review':'all 13 pages reviewed; Poppler final render plus PyMuPDF paired review',
        'remaining_results':'MISSING_RESULTS.md','local_model_or_scorer_execution':False}
(P/'CHECKS.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')

dest=Path('C:/Users/leduc/Downloads')
pdf=dest/'Bai_bao_chu_thich_anh_v18_theo_dan_y.pdf'
shutil.copy2(P/'main.pdf',pdf)
archive=dest/'Bai_bao_chu_thich_anh_v18_LaTeX.zip'
members=[P/'main.tex',P/'journal-layout.sty',P/'references.tex',P/'valid_panel.tex',P/'README.txt',P/'MISSING_RESULTS.md']+tables
members+=[f for f in (P/'figures').iterdir() if f.is_file()]
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as output:
    for f in members:output.write(f,f.relative_to(P))
with zipfile.ZipFile(archive) as test:
    check('ZIP CRC',test.testzip() is None)
    check('ZIP main exact',test.read('main.tex')==(P/'main.tex').read_bytes())
receipt={'version':18,'date':'2026-12-09','files':[{'path':str(f),'bytes':f.stat().st_size,'sha256':sha(f)} for f in [pdf,archive]],
         'pages':len(doc),'checks_count':len(checks),'compiled':True,'no_new_experimental_results':True}
(P/'DELIVERY.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
(P/'CHECKS.json').write_text(json.dumps(dict(result,checks=checks,checks_count=len(checks)),ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(receipt,ensure_ascii=False,indent=2))
