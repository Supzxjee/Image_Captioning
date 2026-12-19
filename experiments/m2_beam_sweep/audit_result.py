from pathlib import Path
import json,hashlib,math
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/beam_sweep_review';read=lambda p:json.loads(p.read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
r=read(C/'result.json');assert read(C/'run_status.json')['complete'] and set(r['results'])=={'3','5','7','10'}
old=read(R/'experiments/m2_ce_rerank/RESULT.json')['metrics']['decoder_rank0'];out={}
for key,a in r['results'].items():
 width=int(key);d=C/f'beam_{width}';assert a['checkpoint_sha256']==r['checkpoint_sha256']=='3fe31a921742e841c0d3863aac9ab9f00b0cd6b46289f3cf36029ac1fa168226'
 assert a['seed']==42 and a['beam_width']==width and a['max_new_tokens']==20
 ids=[]
 for rank in (0,1):
  w=read(d/f'worker{rank}.json');assert w['complete'] and w['beam_width']==width and w['images']==2500
  assert sha(d/f'captions_rank{rank}.json')==w['caption_sha256'] and sha(d/f'beams_rank{rank}.json')==w['beams_sha256']
  beams=read(d/f'beams_rank{rank}.json');captions=read(d/f'captions_rank{rank}.json')
  for beam,caption in zip(beams,captions):
   assert len(beam['candidates'])==width and beam['coco_id']==caption['coco_id']
   assert beam['candidates'][0]['caption']==caption['caption']
   ids.append(beam['coco_id'])
 assert len(ids)==len(set(ids))==5000
 sent=read(d/'chair_output.json')['sentences'];assert {x['image_id'] for x in sent}==set(ids)
 assert sum(bool(x['mscoco_hallucinated_words']) for x in sent)/5000==a['metrics']['CHAIRs']
 assert sum(len(x['mscoco_hallucinated_words']) for x in sent)/sum(len(x['mscoco_generated_words']) for x in sent)==a['metrics']['CHAIRi']
 assert a['timing']['beam_search_ms_per_image']==1000*a['timing']['beam_search_max_seconds']/5000
 if width==5:
  for metric in ['CIDEr','BLEU_1','BLEU_4','METEOR','ROUGE_L','SPICE','CHAIRs','CHAIRi','Recall','NLL']:assert a['metrics'][metric]==old[metric]
 out[key]=dict(metrics=a['metrics'],timing=a['timing'],chair_counts=a['chair_counts'])
result=dict(status='AUDITED_COMPLETE',checkpoint_sha256=r['checkpoint_sha256'],CE_source=read(C/'checkpoint_source.json'),zip_sha256=sha(Path('C:/Users/leduc/Downloads/m2_ce245_seed42_beam_sweep_review.zip')),results=out,checks='4 widths, 20000 unique-per-arm images, beam width and SHA, CHAIR counts, beam5 historical controls, timing arithmetic',evaluation_source_version=None,interpretation='Sensitivity analysis on exposed TEST, keep beam5 fixed. No rerank tested at other widths; single timing pass; beam-search-only throughput.')
(P/'RESULT.json').write_text(json.dumps(result,indent=2)+'\n')
print('PASS 4 widths, 20000images, receipts/beamwidth/hash/CHAIR/timing/beam5 controls')
