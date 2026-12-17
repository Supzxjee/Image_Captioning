from pathlib import Path
import json,hashlib,lzma
P=Path(__file__).resolve().parent;C=P.parent/'bank_only_ablation/test_v245_review_cache'
files={name:(C/name).read_text(encoding='utf8') for name in ['beams_rank0.json','beams_rank1.json','captions_rank0.json','captions_rank1.json','test_lock.json','test_references.json','vocabulary.json','worker0.json','worker1.json']}
for rank in (0,1):
 w=json.loads(files[f'worker{rank}.json'])
 assert w['complete'] and w['images']==2500 and w['checkpoint_sha256']=='3fe31a921742e841c0d3863aac9ab9f00b0cd6b46289f3cf36029ac1fa168226'
 assert hashlib.sha256(files[f'beams_rank{rank}.json'].encode()).hexdigest()==w['beams_sha256']
 assert hashlib.sha256(files[f'captions_rank{rank}.json'].encode()).hexdigest()==w['caption_sha256']
raw=json.dumps(files,separators=(',',':')).encode();packed=lzma.compress(raw);(P/'ce245_beams.xz').write_bytes(packed)
(P/'ASSET.json').write_text(json.dumps(dict(bytes=len(packed),sha256=hashlib.sha256(packed).hexdigest(),raw_sha256=hashlib.sha256(raw).hexdigest(),checkpoint=json.loads(files['worker0.json'])['checkpoint_sha256']),indent=2))
print(len(packed))
