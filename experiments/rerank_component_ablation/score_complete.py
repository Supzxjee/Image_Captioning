"""USER-RUN CPU scorer: four requested metrics, no models."""
import argparse,hashlib,importlib.util,json,os,subprocess,sys,tarfile,urllib.request
from pathlib import Path
from complete_selection import choose,WEIGHTS

def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def download(url,p,expected):
    with urllib.request.urlopen(url,timeout=180) as r:Path(p).write_bytes(r.read())
    if sha(p)!=expected:raise ValueError('Changed asset '+str(p))

def main(a):
    s=read(a.snapshot);out=a.output;out.mkdir(exist_ok=True)
    from importlib.metadata import version
    if version('pycocoevalcap')!='1.2':raise ValueError('Wrong evaluator version')
    package=Path(importlib.util.find_spec('pycocoevalcap.tokenizer.ptbtokenizer').origin).parent.parent
    for stage in s['stages'].values():
        for name,h in stage['evaluator_files'].items():
            if sha(package/name)!=h:raise ValueError('Changed evaluator '+name)
    assets=out/'assets';assets.mkdir();archive=assets/'java8.tar.gz'
    download('https://github.com/adoptium/temurin8-binaries/releases/download/jdk8u472-b08/OpenJDK8U-jre_x64_linux_hotspot_8u472b08.tar.gz',archive,'6f7fb5fd640a0fd00837344b0920cbc4b9b9284b50e66f33789e3b250446a16e')
    with tarfile.open(archive) as t:t.extractall(assets/'jre',filter='data')
    java=list((assets/'jre').rglob('bin/java'))
    if len(java)!=1:raise ValueError('Missing Java8')
    os.environ['PATH']=str(java[0].parent)+os.pathsep+os.environ['PATH']
    chair=assets/'chair';chair.mkdir()
    base='https://raw.githubusercontent.com/Maxlinn/CHAIR-metric-standalone/4087a26211aa2339b9a76307cb8f0321ef691d0a/'
    for name,h in {'chair.py':'98728cd2b7fb8b97420b5f3bf14789dcad1d7d980de9c089b82856217387770d','chair.pkl':'73ce11225febb97df38c5bfad60b3ff6cc25852e9df9a1330673155b4be851c3'}.items():download(base+name,chair/name,h)
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    tokenizer=PTBTokenizer();points={}
    for stage,data in s['stages'].items():
        folder=out/stage;folder.mkdir();refs=data['references'];rows=data['rows']
        ids=[r['coco_id'] for r in rows]
        if len(ids)!=len(set(ids)):raise ValueError('Duplicate ID')
        if len(ids)!=5000 or set(ids)!={r['coco_id'] for r in refs}:raise ValueError('Wrong cohort')
        reference=tokenizer.tokenize({r['coco_id']:[dict(caption=t) for t in r['references']] for r in refs})
        save(folder/'references_ptb.json',reference);points[stage]={}
        for policy in WEIGHTS:
            print('CPU',stage,policy,flush=True)
            captions=[dict(image_id=r['coco_id'],caption=r['captions'][choose(r,policy)]) for r in rows]
            save(folder/(policy+'_captions.json'),captions)
            hyp=tokenizer.tokenize({r['image_id']:[dict(caption=r['caption'])] for r in captions})
            bleu,_=Bleu(4).compute_score(reference,hyp);cider,per=Cider().compute_score(reference,hyp)
            if len(per)!=5000:raise ValueError('Missing CIDEr rows')
            scored=folder/(policy+'_chair.json')
            subprocess.run([sys.executable,str(chair/'chair.py'),'--cap_file',str(folder/(policy+'_captions.json')),'--cache',str(chair/'chair.pkl'),'--save_path',str(scored)],cwd=chair,check=True,timeout=900)
            raw=read(scored);sent=raw['sentences'];expected={r['image_id']:r['caption'] for r in captions}
            if len(sent)!=5000 or {r['image_id'] for r in sent}!=set(ids):raise ValueError('CHAIR cohort')
            if any(r['caption']!=expected[r['image_id']] for r in sent):raise ValueError('CHAIR caption mismatch')
            h=sum(len(r['mscoco_hallucinated_words']) for r in sent);g=sum(len(r['mscoco_generated_words']) for r in sent);flags=sum(bool(r['mscoco_hallucinated_words']) for r in sent)
            if g<=0:raise ValueError('Empty CHAIR denominator')
            m=dict(CIDEr=float(cider),BLEU_4=float(bleu[3]),CHAIRs=flags/5000,CHAIRi=h/g)
            if policy in data['historical']:
                if any(abs(v-data['historical'][policy][k])>1e-7 for k,v in m.items()):raise ValueError('Historical control mismatch '+stage+'/'+policy)
            points[stage][policy]=m
            save(folder/(policy+'_metrics.json'),dict(metrics=m,flags=flags,hallucinated_mentions=h,object_mentions=g))
            save(folder/(policy+'_cider_per_image.json'),[dict(coco_id=int(i),CIDEr=float(v)) for i,v in zip(reference,per)])
    result=dict(status='SEVEN_POLICIES_COMPLETE',metrics=points,weights=WEIGHTS,snapshot_sha256=sha(a.snapshot),scorer_sha256=sha(__file__),selection_sha256=sha(Path(__file__).with_name('complete_selection.py')),models_run=False,weight_tuning=False,VALID_grid='Historical v190 exported separately, not fitted on these checkpoints')
    save(out/'result.json',result)
    import csv
    with (out/'metrics_x100.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerow(['stage','policy','CIDEr','BLEU_4','CHAIRs_percent','CHAIRi_percent'])
        for stage,policies in points.items():
            for policy,m in policies.items():w.writerow([stage,policy,*[100*m[k] for k in ('CIDEr','BLEU_4','CHAIRs','CHAIRi')]])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--output',type=Path,required=True);main(p.parse_args())
