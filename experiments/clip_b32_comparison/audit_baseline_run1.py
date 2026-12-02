"""Audit the preserved review text/receipts without neural or scorer execution."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
def main():
    cached=ROOT/'baseline_run1_review_cache'
    manifest=json.loads((ROOT/'BASELINE_RUN1_ZIP_MANIFEST.json').read_text(encoding='utf-8'))
    expected=json.loads((ROOT/'BASELINE_SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    receipt=json.loads((cached/'source_receipt.json').read_text(encoding='utf-8'))
    checks=0
    for entry in manifest['files']:
        if 'cached_text' in entry:
            assert hashlib.sha256((ROOT/entry['cached_text']).read_bytes()).hexdigest()==entry['sha256']
            checks+=1
    assert receipt['sha256']==expected['source_sha256'];checks+=1
    for name,digest in expected['source_sha256'].items():
        assert hashlib.sha256((cached/'source'/name).read_bytes()).hexdigest()==digest
        checks+=1
    log=(cached/'notebook.log').read_text(encoding='utf-8')
    status=json.loads((cached/'run_status.json').read_text(encoding='utf-8'))
    runtime=json.loads((cached/'cuda_runtime.json').read_text(encoding='utf-8'))
    assert not status['complete'] and status['seed']==42 and status['epochs_requested']==10
    assert status['method']==expected['method']
    assert not any(status[k] for k in ('SCST','test_used','reranking'))
    assert runtime['device_count']==2 and runtime['cuda_available'] and runtime['nccl_available']
    assert not runtime['models_executed']
    assert 'ValueError: B32 H5 model_id must be openai/clip-vit-base-patch32' in log
    assert 'B32 baseline imports PASS; no model instantiated' in log
    assert 'CUDA runtime PASS: two GPUs and NCCL; no model loaded.' in log
    assert not any('epoch' in p['path'].lower() or p['path'].endswith(('.bin','.pth','.pt')) for p in manifest['files'])
    checks+=9
    notebook=ROOT/'B32_CACHE_HEADER_CPU_PROBE.ipynb'
    nb=json.loads(notebook.read_text(encoding='utf-8'))
    for cell in nb['cells']:
        if cell['cell_type']=='code':ast.parse(''.join(cell['source']));checks+=1
    result=dict(status='INCOMPLETE_INPUT_CONTRACT_FAILURE',zip_sha256=manifest['zip_sha256'],
        zip_files=len(manifest['files']),source_payloads_verified=len(expected['source_sha256']),
        metadata_source_checks=checks,training_updates_observed=0,neural_preflight_started=False,
        validation_or_test_metrics_available=False,checkpoint_in_review=False,
        failure='H5 root model_id differs from required B32 value; actual value not logged',
        runtime=runtime,run_provenance='Save Version and owner/notebook pending user',
        next_action='Run CPU header probe; do not rerun baseline/Full GPU or relax identity guard yet',
        probe=dict(path=notebook.name,sha256=hashlib.sha256(notebook.read_bytes()).hexdigest(),
                   mock_tests_passed=4,actual_H5_read_locally=False),
        limits=['Missing versus different model metadata not distinguishable from this log.',
                'No checkpoint binary, local Torch/model/scorer or Kaggle run executed by assistant.'])
    (ROOT/'BASELINE_RUN1_RESULT.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
