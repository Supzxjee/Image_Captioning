"""User-run POS stage in isolated pinned environment, no image/model inference."""
import json,sys,re,unicodedata,hashlib
from pathlib import Path
from importlib.metadata import version
from lemma_correction import corrected_lemma

def main(c):
    import spacy
    if version('spacy')!='3.8.11' or version('en-core-web-sm')!='3.8.0':raise ValueError('POS versions differ')
    raw=Path(c['dataset_json']).read_bytes()
    if hashlib.sha256(raw).hexdigest()!='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d':raise ValueError('Wrong Karpathy metadata')
    images=sorted([x for x in json.loads(raw)['images'] if x['split']=='val'],key=lambda x:x['cocoid'])
    if len(images)!=5000 or len({x['cocoid'] for x in images})!=5000:raise ValueError('Wrong VALID cohort')
    nlp=spacy.load('en_core_web_sm',exclude=['parser','ner'])
    refs=[dict(coco_id=x['cocoid'],filepath=x['filepath'],filename=x['filename'],captions=[s['raw'] for s in x['sentences']],noun=set(),verb=set()) for x in images]
    texts=[(text,i) for i,x in enumerate(refs) for text in x['captions']]
    for j,(doc,i) in enumerate(nlp.pipe(texts,as_tuples=True,batch_size=256,n_process=1),1):
        for token in doc:
            kind='noun' if token.pos_ in ('NOUN','PROPN') else 'verb' if token.pos_=='VERB' else None
            word=unicodedata.normalize('NFKC',corrected_lemma(token.text,token.pos_,token.lemma_)).lower()
            if kind and re.fullmatch('[a-z]+',word):refs[i][kind].add(word)
        if j%2500==0:print('VALID reference POS',j,'/',len(texts),flush=True)
    for x in refs:
        for kind in ['noun','verb']:x[kind]=sorted(x[kind])
    out=Path(c['output']);(out/'valid_references.json').write_text(json.dumps(refs,ensure_ascii=False),encoding='utf-8')
    (out/'pos_receipt.json').write_text(json.dumps(dict(spacy=version('spacy'),model=version('en-core-web-sm'),images=len(refs),captions=len(texts),metadata_sha256=hashlib.sha256(raw).hexdigest()),indent=2))

if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
