"""Metadata/statistics audit only. No Torch, checkpoint loading or scorers."""
from pathlib import Path
import json,hashlib,statistics
P=Path(__file__).resolve().parent;R=P.parents[1]
read=lambda p:json.loads(p.read_bytes())
C=R/'.git/seed44_247_recovery';T=C/'download/m2_only_bank_alignment_seed44_full10'
inventory=read(C/'inventory.json');assert inventory['source']=='ducanh3/notebook7bc83c4c76/247'
for row in inventory['files']:
 p=C/row['path'];assert p.stat().st_size==row['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==row['sha256']
identity=read(T/'identity.json');progress=read(T/'progress.json');receipt=read(T/'source_receipt.json')
build=read(R/'experiments/m2_additional_seeds/BUILD.json')['M2_CE_SEED44_FULL10_2GPU.ipynb']
assert receipt['sha256']==build['payload_sha256'] and identity['source']==receipt
for name,h in receipt['sha256'].items():assert hashlib.sha256((T/'source'/name).read_bytes()).hexdigest()==h
expected=dict(seed=44,method='bank_only_parallel3_xe10_v1',epochs=10,global_batch=32,dropout=.2,decoder_layers=3,sharing=False,sampler='image_grouped_44_plus_epoch',test_used=False)
assert all(identity.get(k)==v for k,v in expected.items())
latest=read(T/'checkpoint_receipt.json');best=read(T/'best_receipt.json');history=progress['history']
assert [x['epoch'] for x in history]==list(range(1,10))
assert progress['updates']==latest['updates']==164500 and progress['batch_cursor']==5101 and progress['epoch']==10
assert progress['updates']==9*17711+progress['batch_cursor']
assert progress['caption_events']==9*566747+32*progress['batch_cursor']
assert max(history,key=lambda x:x['CIDEr'])['epoch']==progress['best_epoch']==best['epoch']==7
assert best['CIDEr']==progress['best_CIDEr']
cohort=None
for row in history:
 folder=T/f"evaluations/epoch_{row['epoch']:02d}";per=read(folder/'cider_per_image.json');score=read(folder/'result.json')
 assert len(per)==len({x['coco_id'] for x in per})==5000
 ids={x['coco_id'] for x in per}
 if cohort is None:cohort=ids
 assert ids==cohort and abs(statistics.mean(x['CIDEr'] for x in per)-row['CIDEr'])<1e-12
 assert score['CIDEr']==row['CIDEr']
 if (folder/'val_rank0.json').exists():
  captions=read(folder/'val_rank0.json')+read(folder/'val_rank1.json')
  assert len(captions)==5000 and {x['coco_id'] for x in captions}==cohort
out=dict(status='CE44_PARTIAL_AT_EPOCH10',source_version=inventory['source'],seed=44,completed_epochs=9,
 saved_updates=progress['updates'],target_updates=177110,remaining_updates=177110-progress['updates'],
 saved_batch_cursor=5101,latest_checkpoint=latest,best_receipt=best,history=history,
 review_zip_sha256='4e9cccc99bc9153dfd9487423e8653451fe6d2f011d6c6120ae98b7ea0017105',
 audit=dict(inventory_hashes=True,source_hashes=True,identity=True,cursor=True,VALID_means_epochs=9,weights_not_downloaded=True),
 explanation='Kernel log ends around 43201 seconds before parent finally, consistent with an externally stopped session. Exact stop reason not established.',
 conclusion='Not complete CE10. Best7 VALID122.0131 is provisional, not TEST. Continue from saved checkpoint to finish schedule if user accepts continuation.')
(P/'RESULT.json').write_text(json.dumps(out,indent=2));print('Seed44',out['status'],'remaining',out['remaining_updates'])
C=R/'.git/m2_ce43_test_rr';status=read(C/'run_status.json');assert not status['complete']
manifest=read(C/'source_receipt.json')['sha256'];expected=read(R/'experiments/m2_seed43_test_rerank/BUILD.json')['payload_sha256'];assert manifest==expected
for n,h in manifest.items():assert hashlib.sha256((C/'source'/n).read_bytes()).hexdigest()==h
log=(C/'notebook.log').read_text(encoding='utf-8');assert "Permission 'kernels.get' was denied" in log
assert not (C/'beams_rank0.json').exists() and not (C/'result.json').exists()
failure=dict(status='BLOCKED_CHECKPOINT_API_ACCESS',source='ducanh3/notebook7bc83c4c76/232',seed=43,
 no_TEST_or_rerank_results=True,source_hashes_passed=True,source_routing_preflight_passed='Exact TEST source API routing PASS' in log,
 reason="Permission kernels.get denied for private/source notebook. This is an access failure before checkpoint load, not a model failure.",
 recovery='Run with a Kaggle Secret authorized for the source notebook, or mount exact best.bin and use CHECKPOINT_ROOT; existing notebook already supports both.',
 review_zip_sha256='3f341841b43599b47a17e0d81eab69dcaed432e30ad9028b88126fab929ba39c')
(R/'experiments/m2_seed43_test_rerank/RUN1_RESULT.json').write_text(json.dumps(failure,indent=2));print('Seed43',failure['status'])
