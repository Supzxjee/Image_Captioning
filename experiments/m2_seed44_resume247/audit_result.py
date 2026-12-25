"""Saved metadata and numeric checks, no Torch/scorer execution."""
from pathlib import Path
import json,hashlib,statistics
P=Path(__file__).resolve().parent;R=P.parents[1];C=R/'.git/m2_seed44_resume247_review';OLD=R/'.git/seed44_247_recovery/download/m2_only_bank_alignment_seed44_full10'
read=lambda p:json.loads(p.read_bytes())
r=read(C/'result.json');s=read(C/'progress.json');prior=read(OLD/'progress.json');identity=read(C/'identity.json');receipt=read(C/'source_receipt.json')
assert read(C/'run_status.json')['complete'] and r['status']=='BANK_ONLY_PARALLEL3_XE10_COMPLETE'
assert r['seed']==44 and r['updates']==s['updates']==177110 and s['epoch']==11 and s['batch_cursor']==0
assert r['caption_events']==s['caption_events']==5667470
assert s['history'][:9]==prior['history'] and [x['epoch'] for x in s['history']]==list(range(1,11))
assert identity==read(OLD/'identity.json') and receipt==identity['source']
for n,h in receipt['sha256'].items():assert hashlib.sha256((C/'source'/n).read_bytes()).hexdigest()==h
align=read(C/'resume_log_alignment.json');assert align['updates']==164500 and align['trailing_unsaved_log_records']==3
raw=(C/'training.jsonl').read_bytes();expected=read(OLD/'checkpoint_receipt.json')['training_log_sha256'];oldraw=(OLD/'training.jsonl').read_bytes()
prefix=b''.join(x for x in oldraw.splitlines(True) if json.loads(x)['updates']<=164500)
assert hashlib.sha256(prefix).hexdigest()==expected and raw.startswith(prefix)
assert hashlib.sha256(raw).hexdigest()==read(C/'checkpoint_receipt.json')['training_log_sha256']
assert read(C/'best_receipt.json')==read(OLD/'best_receipt.json')
assert r['best_epoch']==max(s['history'],key=lambda x:x['CIDEr'])['epoch']==7
for row in s['history']:
 folder=C/f"evaluations/epoch_{row['epoch']:02d}"
 for n,h in row['files_sha256'].items():assert hashlib.sha256((folder/n).read_bytes()).hexdigest()==h
 per=read(folder/'cider_per_image.json');assert len(per)==5000 and abs(statistics.mean(x['CIDEr'] for x in per)-row['CIDEr'])<1e-12
for epoch in ['7','10']:
 m=r['metrics_by_epoch'][epoch];sent=read(C/f'quality/epoch_{int(epoch):02d}/chair_output.json')['sentences']
 assert len(sent)==len({x['image_id'] for x in sent})==5000
 h=sum(len(x['mscoco_hallucinated_words']) for x in sent);g=sum(len(x['mscoco_generated_words']) for x in sent)
 assert m['CHAIRs']==sum(bool(x['mscoco_hallucinated_words']) for x in sent)/5000 and m['CHAIRi']==h/g
 assert m['Recall']==sum(len(set(x['mscoco_gt_words'])&set(x['mscoco_generated_words'])) for x in sent)/sum(len(set(x['mscoco_gt_words'])) for x in sent)
result=dict(r,source_version='ducanh3/notebook7bc83c4c76/250',checkpoint_sha256=read(C/'best_receipt.json')['sha256'],
 zip_sha256='b96be78bcc23f9c68d7b54ee32c86a3cbf3c76b6050290b3a9325c26c9990ea1',
 audit=dict(source_identity_hashes=True,all10_VALID_means=True,history9_preserved=True,training_log_prefix=True,latest_log_hash=True,CHAIR_Recall=True,binary_weights_loaded=False),
 TEST_metrics_available=False)
(P/'RESULT.json').write_text(json.dumps(result,indent=2));print('CE44 COMPLETE best7 VALID',100*r['metrics_by_epoch']['7']['CIDEr'])
