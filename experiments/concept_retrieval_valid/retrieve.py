"""Kaggle user-run global CLIP retrieval; no training or TEST inference."""
import json,sys,hashlib,csv,html,base64,random
from pathlib import Path
from metrics import one_image,summarize

def main(c):
    import torch,numpy as np
    from PIL import Image
    from transformers import CLIPModel,CLIPProcessor
    from huggingface_hub import snapshot_download
    from bank_only_test_data import checkpoint,validate_checkpoint_state,CHECKPOINT_SHA
    torch.set_num_threads(2)
    if not torch.cuda.is_available():raise RuntimeError('Select GPU for CLIP VALID image encoding')
    device='cuda:0';torch.backends.cuda.matmul.allow_tf32=False
    root=Path(__file__).parent;out=Path(c['output']);read=lambda p:json.loads(p.read_text())
    labels=read(root/'bank_words_corrected.json')
    if hashlib.sha256((root/'bank_words_corrected.json').read_bytes()).hexdigest()!='cec76a0229f30361235a4b64e9712ac6bb2e79fc62a9241079a7af3fa95d13ac':raise ValueError('Wrong bank words/order')
    ck=torch.load(checkpoint(c['checkpoint_root']),map_location='cpu',weights_only=False);validate_checkpoint_state(ck)
    banks={kind:ck['model']['core.'+plural].float().clone() for kind,plural in [('noun','nouns'),('verb','verbs')]};del ck
    lock=read(root/'CLIP_LOCK.json');assets=Path(snapshot_download(lock['id'],revision=lock['revision'],allow_patterns=list(lock['files_sha256'])))
    for name,h in lock['files_sha256'].items():
        if hashlib.sha256((assets/name).read_bytes()).hexdigest()!=h:raise ValueError('Changed CLIP asset '+name)
    processor=CLIPProcessor.from_pretrained(assets,local_files_only=True)
    model=CLIPModel.from_pretrained(assets,local_files_only=True,use_safetensors=False,attn_implementation='eager').float().to(device).eval()
    refs=read(out/'valid_references.json');assert len(refs)==5000
    # Validate text/image joint space against frozen checkpoint bank, not dimensions alone.
    space_check={}
    with torch.inference_mode():
        for kind,b in banks.items():
            if b.shape!=(len(labels[kind]),512) or not torch.isfinite(b).all():raise ValueError('Bank dimensions/finite')
            if not torch.allclose(b.norm(dim=1),torch.ones(len(b)),atol=3e-6,rtol=0):raise ValueError('Bank not normalized')
            ids=[0,len(b)//3,2*len(b)//3,len(b)-1]
            texts=[labels[kind+'_template'].format(lemma=labels[kind][i]['word']) for i in ids]
            inp=processor(text=texts,return_tensors='pt',padding=True,truncation=True,max_length=77)
            v=model.get_text_features(**{k:x.to(device) for k,x in inp.items()});v=torch.nn.functional.normalize(v.float(),dim=-1).cpu()
            similarities=(v*b[ids]).sum(-1);space_check[kind]=similarities.tolist()
            if float(similarities.min())<.9999:raise ValueError('Bank/image CLIP spaces differ')
    (out/'space_check.json').write_text(json.dumps(space_check,indent=2))
    data_root=Path(c['dataset_json']).parent;paths=[]
    for x in refs:
        candidates=[p for p in [data_root/x['filepath']/x['filename'],data_root/'images'/x['filepath']/x['filename']] if p.is_file()]
        if len(candidates)!=1:raise FileNotFoundError('Need one VALID JPEG (root or root/images): '+x['filename'])
        paths.append(candidates[0])
    vectors=np.lib.format.open_memmap(out/'global_valid.npy',mode='w+',dtype='float32',shape=(5000,512))
    receipts=[]
    with torch.inference_mode():
        for start in range(0,5000,32):
            images=[]
            for x,p in zip(refs[start:start+32],paths[start:start+32]):
                with Image.open(p) as im:images.append(im.convert('RGB'))
                receipts.append(dict(coco_id=x['coco_id'],filename=x['filename'],image_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            inp=processor(images=images,return_tensors='pt')
            v=model.get_image_features(pixel_values=inp['pixel_values'].to(device))
            vectors[start:start+len(images)]=torch.nn.functional.normalize(v.float(),dim=-1).cpu().numpy()
            vectors.flush()
            if start%320==0:print('VALID global CLIP',start+len(images),'/5000',flush=True)
    if not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1,atol=2e-6):raise ValueError('Invalid global cache')
    np.savez(out/'frozen_banks.npz',**{k:v.numpy() for k,v in banks.items()})
    summary={};retrieval={};csvrows=[]
    for kind,ks in [('noun',[16,32,64,128]),('verb',[8,16,32,64])]:
        words=[x['word'] for x in labels[kind]];scores=torch.from_numpy(np.asarray(vectors).copy())@banks[kind].T
        # Stable sorting gives deterministic bank-index tie breaking.
        order=torch.argsort(scores,dim=1,descending=True,stable=True)[:,:max(ks)]
        rows=[]
        for j,x in enumerate(refs):
            ids=order[j].tolist();rows.append(dict(coco_id=x['coco_id'],reference=x[kind],
                retrieved=[words[i] for i in ids],cosines=[float(scores[j,i]) for i in ids]))
        retrieval[kind]=rows;summary[kind]={}
        for k in ks:
            actual=summarize([one_image(x[kind],words,r['retrieved'],k) for x,r in zip(refs,rows)])
            prior=summarize([one_image(x[kind],words,words,k) for x in refs])
            summary[kind][str(k)]=dict(image_retrieval=actual,train_frequency_prior=prior)
            csvrows.extend([dict(kind=kind,k=k,policy=policy,**value) for policy,value in [('image',actual),('frequency',prior)]])
        (out/(kind+'_retrieval.json')).write_text(json.dumps(rows,ensure_ascii=False),encoding='utf-8')
        print(kind,json.dumps(summary[kind]),flush=True)
    with (out/'metrics.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(csvrows[0]));w.writeheader();w.writerows(csvrows)
    selected=sorted(random.Random(42).sample(range(5000),20));blocks=[]
    for i in selected:
        x=refs[i];uri='data:image/jpeg;base64,'+base64.b64encode(paths[i].read_bytes()).decode()
        block='<h2>COCO '+str(x['coco_id'])+'</h2><img style="max-width:400px;max-height:300px" src="'+uri+'"><p>'+html.escape(' | '.join(x['captions']))+'</p>'
        for kind,k in [('noun',64),('verb',32)]:
            block+='<p><b>'+kind+' reference:</b> '+html.escape(', '.join(x[kind]))+'</p><p><b>Top'+str(k)+':</b> '+html.escape(', '.join(retrieval[kind][i]['retrieved'][:k]))+'</p>'
        blocks.append(block)
    (out/'sample20.html').write_text('<!doctype html><meta charset="utf-8"><title>VALID concept retrieval</title><style>body{font:16px Arial;max-width:1100px;margin:auto}p{line-height:1.5}h2{border-top:1px solid #aaa;padding-top:20px}</style><h1>20 random VALID images, seed42</h1><p>Reference overlap is not visual correctness. Missing reference words need not be hallucinations.</p>'+''.join(blocks),encoding='utf-8')
    (out/'image_receipt.json').write_text(json.dumps(receipts),encoding='utf-8')
    files=['global_valid.npy','frozen_banks.npz','valid_references.json','image_receipt.json','noun_retrieval.json','verb_retrieval.json']
    (out/'cache_receipt.json').write_text(json.dumps(dict(clip=lock,checkpoint_sha256=CHECKPOINT_SHA,split='val',images=5000,sample20_ids=[refs[i]['coco_id'] for i in selected],files_sha256={n:hashlib.sha256((out/n).read_bytes()).hexdigest() for n in files}),indent=2))
    (out/'result.json').write_text(json.dumps(dict(status='CONCEPT_RETRIEVAL_VALID_COMPLETE',training=False,test_used=False,images=5000,summary=summary,
        caveat='Reference concept retrieval only; no K selected automatically and no downstream caption claim.'),indent=2))

if __name__=='__main__':main(json.loads(Path(sys.argv[1]).read_text()))
