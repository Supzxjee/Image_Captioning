"""USER-RUN: serialize saved VALID beams/features, no model or scorer."""
import gzip,hashlib,json
from pathlib import Path
from captioning.multiscore_reranking import rerank_multiscore
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def package(root):
    root=Path(root);stages={}
    for stage in ('CE43','SCST2_43'):
        out=root/stage;rerank=out/'rerank';beam={};scores={}
        for rank in (0,1):
            p=out/f'beams_rank{rank}.json';w=read(out/f'worker{rank}.json')
            if not w['complete'] or sha(p)!=w['beams_sha256']:raise ValueError('Incomplete beams')
            for r in read(p):
                if r['coco_id'] in beam:raise ValueError('Duplicate beam ID')
                beam[r['coco_id']]=r
            p=rerank/f'scores_rank{rank}.jsonl';w=read(rerank/f'worker{rank}.json')
            if not w['complete'] or sha(p)!=w['scores_sha256']:raise ValueError('Incomplete CLIP scores')
            for line in p.read_text().splitlines():
                r=json.loads(line)
                if r['coco_id'] in scores:raise ValueError('Duplicate score ID')
                scores[r['coco_id']]=r
        inputs={r['coco_id']:r for r in read(rerank/'inference_inputs.json')};refs=read(out/'test_references.json');ids=read(out/'test_lock.json')['expected_test_ids']
        if len(ids)!=5000 or set(ids)!=set(beam) or set(ids)!=set(scores) or set(ids)!=set(inputs) or set(ids)!={r['coco_id'] for r in refs}:raise ValueError('Wrong VALID cohorts')
        rows=[]
        for i in ids:
            candidates=[dict(c,clipscore=v) for c,v in zip(beam[i]['candidates'],scores[i]['clipscore'])]
            if len(candidates)!=5:raise ValueError('Need5 candidates')
            selected,enriched=rerank_multiscore(dict(candidates=candidates),inputs[i]['detected'],.4,.3,1.)
            if selected['original_rank']!=scores[i]['selected_rank']:raise ValueError('Original selector replay')
            rows.append(dict(coco_id=i,candidates=enriched,selected_rank=selected['original_rank']))
        stages[stage]=dict(records=rows,references=refs,checkpoint=read(out/'checkpoint_source.json'),split='val')
    if stages['CE43']['references']!=stages['SCST2_43']['references']:raise ValueError('Reference mismatch')
    raw=json.dumps(dict(schema='current_VALID5000_candidates_v1',arms=stages,training=False,test_used=False),ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    target=root/'VALID_CANDIDATES.json.gz';target.write_bytes(gzip.compress(raw,mtime=0))
    (root/'VALID_BUNDLE_RECEIPT.json').write_text(json.dumps(dict(sha256=sha(target),raw_sha256=hashlib.sha256(raw).hexdigest(),images_per_arm=5000,candidates_per_arm=25000,stages=list(stages)),indent=2)+'\n')

if __name__=='__main__':
    import sys
    package(sys.argv[1])
