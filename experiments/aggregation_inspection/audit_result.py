"""Metadata-only audit of user's cached review; no Torch/model execution."""
from pathlib import Path
import json,hashlib,statistics,shutil
P=Path(__file__).resolve().parent;R=P.parents[1];cache=R/'.git/aggregation_v2_review'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
build=read(P/'BUILD.json');receipt=read(cache/'source_receipt.json')
assert receipt['sha256']==build['payload_sha256']
for n,h in receipt['sha256'].items():assert hashlib.sha256((cache/'source'/n).read_bytes()).hexdigest()==h
result=read(cache/'result.json');status=read(cache/'run_status.json')
assert status['complete'] and result['status']=='AGGREGATION_INSPECTION_COMPLETE'
assert result['checkpoint_sha256']=='3fe31a921742e841c0d3863aac9ab9f00b0cd6b46289f3cf36029ac1fa168226'
derived={}
for kind,N in [('noun',5269),('verb',1594)]:
 rows=read(cache/(kind+'_prototypes.json'));pairs=read(cache/(kind+'_redundancy.json'))
 assert len(rows)==150 and [x['prototype'] for x in rows]==list(range(1,151))
 assert len(pairs)==150*149//2
 assert {(x['first'],x['second']) for x in pairs}=={(j,k) for j in range(1,151) for k in range(j+1,151)}
 for x in rows:
  assert len(x['weight_top10'])==10 and len(x['cosine_top10'])==10
  assert 0<=x['normalized_entropy']<=1.000001
  assert abs(sum(t['weight'] for t in x['weight_top10'])-x['top10_mass'])<1e-7
 for mean,key,tol in [('mean_normalized_entropy','normalized_entropy',1e-6),('mean_effective_lemmas','effective_lemmas',1e-3),('mean_top10_mass','top10_mass',1e-8)]:
  assert abs(statistics.mean(x[key] for x in rows)-result['summary'][kind][mean])<tol
 assert abs(statistics.mean(x['cosine'] for x in pairs)-result['summary'][kind]['mean_pairwise_cosine'])<1e-12
 diag=read(cache/(kind+'_normalization_diagnostic.json'))
 assert diag['reference_sum_error']<1e-12 and diag['max_absolute_difference']<2e-9
 derived[kind]=dict(uniform_top10_mass=10/N,top10_mass_vs_uniform=result['summary'][kind]['mean_top10_mass']/(10/N),
  minimum_pairwise_cosine=min(x['cosine'] for x in pairs),maximum_pairwise_cosine=max(x['cosine'] for x in pairs),
  minimum_entropy=min(x['normalized_entropy'] for x in rows),
  distinct_cosine_top1=len({x['cosine_top10'][0]['lemma'] for x in rows}),normalization=diag)
zip_path=Path.home()/'Downloads/m2_ce42_aggregation_inspection_v2_run1_review.zip'
output=dict(**result,review_zip_sha256=hashlib.sha256(zip_path.read_bytes()).hexdigest(),
 audit=dict(source_hashes=True,rows=300,pairs=22350,summary_recomputed=True,Torch_imported=False),derived=derived,
 interpretation='Nearly uniform aggregation and near-collinear prototypes within each branch. No evidence here of 150 distinct semantic topics. Does not establish model uselessness or exact equality of prototypes.')
(P/'RESULT.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf-8')
shutil.copy2(cache/'report.html',Path.home()/'Downloads/M2_CE42_Aggregation_report.html')
print(json.dumps(output['derived'],indent=2))
