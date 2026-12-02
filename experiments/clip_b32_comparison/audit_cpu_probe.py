"""Audit cached CPU report/source consistency; no H5/model/scorer execution."""
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parent
def main():
    cache=json.loads((ROOT/'CPU_PROBE_REVIEW_CACHE.json').read_text(encoding='utf-8'))
    files={r['path']:r for r in cache['files']}
    checks=0
    for r in files.values():
        assert hashlib.sha256(r['text'].encode()).hexdigest()==r['sha256'];checks+=1
    report=json.loads(files['cache_headers.json']['text'])
    recognized=[]
    for revision in ('b3146a8','745f02d'):
        p=subprocess.run(['git','show',revision+':experiments/clip_b32_comparison/cache_header_probe.py'],
                         cwd=ROOT,check=True,capture_output=True)
        if hashlib.sha256(p.stdout).hexdigest()==files['probe_source.py']['sha256']:
            recognized.append(revision)
    assert recognized;checks+=1
    assert report['complete'] and len(report['files'])==2;checks+=1
    assert not any(report[k] for k in ('model_executed','training_executed','test_opened','full_features_copied'));checks+=1
    assert report['dataset_json_sha256']=='2fd999220673258012acfb411a4e7e66af7d488050b2519b0badcc49b7600b8d';checks+=1
    summary=[]
    for r,n,name in zip(report['files'],(113287,5000),('train_visual_features.h5','val_visual_features.h5')):
        assert Path(r['path']).name==name;checks+=1
        assert r['datasets']['features']['shape']==[n,197,768];checks+=1
        assert r['datasets']['features']['dtype']=='float16';checks+=1
        assert r['datasets']['features']['chunks']==[1,197,768];checks+=1
        assert r['datasets']['features']['compression'] is None;checks+=1
        assert r['root_attributes']['values']['feature_layout']=='features[i] belongs to imgids[i]';checks+=1
        assert not r['root_model_id_present'] and r['root_model_id_actual'] is None;checks+=1
        assert not r['raw_B32_shape_compatible'] and not r['encoder_identity_verified'];checks+=1
        assert r['ids']['count']==r['ids']['unique']==n;checks+=1
        assert r['id_namespace_checks']['imgid']==dict(exact_match=True,missing=0,foreign=0);checks+=1
        assert not r['id_namespace_checks']['cocoid']['exact_match'];checks+=1
        assert r['feature_rows_read']==len(r['feature_samples'])==3;checks+=1
        for sample in r['feature_samples']:
            assert sample['finite'] and not sample['all_zero'] and sample['shape']==[197,768];checks+=1
        summary.append(dict(name=name,shape=[n,197,768],dtype='float16',model_id=None,
                            id_namespace='Karpathy imgid',id_coverage='exact according to CPU report',
                            sampled_rows=3,samples_finite_nonzero=True))
    result=dict(status='CPU_PROBE_COMPLETE_B32_224_CACHE_CONTRACT_NOT_MET',
        zip_sha256=cache['zip_sha256'],source_matches_git=recognized,checks_passed=checks,files=summary,
        required_B32_224_raw_shape=['N',50,768],required_B32_224_without_CLS=['N',49,768],
        encoder_identity='User confirmed wrong dataset was B16; H5 metadata itself has no encoder identity',
        user_confirmation='2026-12-02: user attached B16 dataset by mistake; supplied different B32 paths afterwards',
        interpretation='197 tokens is compatible with a 14x14 spatial grid plus CLS, not the planned 7x7 grid.',
        hypothesis='B16 at 224 is consistent, but shape alone does not establish encoder identity.',
        action='Update TRAIN/VALID paths to user-corrected B32 dataset; keep recipe/guards and verify new headers on CPU.',
        new_cache_extraction_authorized=False,training_executed=False,
        limits=['Audit checks internal report/source consistency; full IDs/H5 arrays not independently reread.',
                'Only 3 rows per file sampled; not a full feature integrity check.',
                'Blank earlier UI is not explained by this completed artifact; no runtime timing in report.',
                'Save Version/owner of CPU probe pending user.'],
        model_config_sources=[
            'https://huggingface.co/openai/clip-vit-base-patch32/resolve/main/config.json',
            'https://huggingface.co/openai/clip-vit-base-patch16/raw/main/config.json'])
    (ROOT/'CPU_PROBE_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
