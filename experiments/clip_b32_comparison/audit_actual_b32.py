"""Audit actual B32 CPU report and the frozen reader sidecar, without models."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
def main():
    cache=json.loads((ROOT/'ACTUAL_B32_CPU_REVIEW_CACHE.json').read_text(encoding='utf-8'))
    entries={r['path']:r for r in cache['files']}
    checks=0
    for r in entries.values():
        assert hashlib.sha256(r['text'].encode()).hexdigest()==r['sha256'];checks+=1
    source=subprocess.run(['git','show','600412e:experiments/clip_b32_comparison/cache_header_probe.py'],
                          cwd=ROOT,check=True,capture_output=True).stdout
    assert hashlib.sha256(source).hexdigest()==entries['probe_source.py']['sha256'];checks+=1
    report=json.loads(entries['cache_headers.json']['text'])
    sidecar=json.loads((ROOT/'B32_REVIEWED_CACHE.json').read_text(encoding='utf-8'))
    assert report['complete'] and len(report['files'])==len(sidecar['files'])==2;checks+=1
    assert not any(report[k] for k in ('model_executed','training_executed','test_opened','full_features_copied'));checks+=1
    assert report['dataset_json_sha256']=='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d';checks+=1
    for r,s,n in zip(report['files'],sidecar['files'],(113287,5000)):
        assert r['path']==s['path'] and r['bytes']==s['bytes'];checks+=1
        assert r['datasets']['features']['shape']==s['shape']==[n,50,768];checks+=1
        assert r['datasets']['features']['dtype']==s['dtype']=='float16';checks+=1
        assert r['datasets']['features']['chunks']==[1,50,768];checks+=1
        assert r['root_attributes']['values']['feature_layout']=='features[i] belongs to imgids[i]';checks+=1
        assert not r['root_model_id_present'] and r['root_model_id_actual'] is None;checks+=1
        assert r['raw_B32_shape_compatible'] and not r['encoder_identity_verified'];checks+=1
        assert r['ids']['count']==r['ids']['unique']==n and r['ids']['sha256']==s['imgids_sha256'];checks+=1
        assert r['id_namespace_checks']['imgid']==dict(exact_match=True,missing=0,foreign=0);checks+=1
        assert r['feature_rows_read']==len(r['feature_samples'])==len(s['samples'])==3;checks+=1
        for raw,pinned in zip(r['feature_samples'],s['samples']):
            assert raw['finite'] and not raw['all_zero'] and raw['shape']==[50,768];checks+=1
            assert {k:raw[k] for k in ('row','sha256')}==pinned;checks+=1
    result=dict(status='METADATA_COMPATIBLE_USER_DECLARED_B32_ENCODER',
        zip_sha256=cache['zip_sha256'],source_matches_git='600412e',metadata_checks=checks,
        declared_model=sidecar['declared_model'],encoder_independently_verified=False,
        train_shape=[113287,50,768],valid_shape=[5000,50,768],dtype='float16',
        model_id_in_H5=False,patches_after_CLS=49,id_namespace='Karpathy imgid',
        sampled_rows=6,training_or_local_model_run=False,
        fix='TrainV3 accepts missing model_id only for the pinned reviewed user-declared cache; retains all conflicting metadata/shape/ID/sample checks.',
        training_checks=dict(static=50,NumPy_mock=42,GPU_DDP_executed=False),
        limits=['IDs/hash/feature properties are from CPU report; H5 not independently reread locally.',
                'Only 3 rows per file sampled, not full H5 integrity proof.',
                'Encoder/revision/Resize-noCrop geometry rely on declared source; no extraction receipt in H5.',
                'CPU probe output Save Version/notebook not supplied.'])
    (ROOT/'ACTUAL_B32_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
