"""CPU-only exact-version Output inventory. No Torch, weights or caption scoring."""
import hashlib
import json
import re
from pathlib import Path

METHOD = 'matched_visual_parallel3_xe10_v1'
BEST_SHA = '1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc'
METADATA = {'identity.json', 'progress.json', 'source_receipt.json',
            'best_receipt.json', 'checkpoint_receipt.json'}
PATTERN = r'(^|/)(best[.]bin|checkpoint[.]bin|.*[.](json|jsonl))$'

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def classify(root, expected_hashes):
    records = []
    for path in sorted(root.rglob('identity.json')):
        identity = read(path)
        record = {'path': str(path.relative_to(root)), 'method': identity.get('method'),
                  'seed': identity.get('seed'), 'metadata_match': False}
        parent = path.parent
        if identity.get('method') == METHOD and identity.get('seed') == 43:
            missing = sorted(name for name in METADATA if not (parent / name).is_file())
            record['missing_metadata'] = missing
            if not missing:
                state, best = read(parent/'progress.json'), read(parent/'best_receipt.json')
                receipt = read(parent/'source_receipt.json')
                history = state.get('history', [])
                maximum = max(history, key=lambda row: row['CIDEr']) if history else {}
                record.update(best_epoch=best.get('epoch'), best_sha256=best.get('sha256'),
                              updates=state.get('updates'))
                recipe = {'global_batch':32, 'epochs':10, 'dropout':.2, 'decoder_layers':3,
                          'sharing':False, 'sampler':'image_grouped_43_plus_epoch', 'test_used':False}
                record['metadata_match'] = (
                    all(identity.get(k) == v for k,v in recipe.items())
                    and receipt.get('sha256') == expected_hashes and identity.get('source') == receipt
                    and state.get('updates') == 177110 and state.get('epoch') == 11
                    and state.get('caption_events') == 5667470 and state.get('phase') == 'train'
                    and [r.get('epoch') for r in history] == list(range(1,11))
                    and maximum.get('epoch') == best.get('epoch') == state.get('best_epoch') == 8
                    and maximum.get('CIDEr') == best.get('CIDEr') == state.get('best_CIDEr')
                    and best.get('sha256') == BEST_SHA and best.get('test_used') is False)
        records.append(record)
    return records

def main(config_path):
    import requests
    from kaggle.api.kaggle_api_extended import KaggleApi, ApiListKernelSessionOutputRequest
    config = read(Path(config_path));out = Path(config['output']);out.mkdir(exist_ok=True)
    api = KaggleApi();api.authenticate()
    result = {'training':False, 'model_loaded':False, 'weights_downloaded':False,
              'versions':[], 'metadata_only_not_binary_verification':True}
    try:
        for version in config['versions']:
            owner, slug, label = version.split('/')
            entry = {'source':version, 'files':[], 'status':'STARTED'}
            result['versions'].append(entry)
            root = out / ('v'+label);root.mkdir(exist_ok=True)
            try:
                token = None
                for page in range(50):
                    with api.build_kaggle_client() as client:
                        request = ApiListKernelSessionOutputRequest()
                        request.user_name = owner;request.kernel_slug = slug
                        request.version_label = api._kernel_version_label(label)
                        api._set_paging(request, 100, token)
                        response = client.kernels.kernels_api_client.list_kernel_session_output(request)
                    for item in response.files or []:
                        name = item.file_name
                        entry['files'].append({'name':name, 'old_filter_matches':bool(re.search(PATTERN,name))})
                        if Path(name).name not in METADATA:continue
                        target = (root/name).resolve()
                        if not target.is_relative_to(root.resolve()):raise ValueError('Unsafe Output path')
                        chunks = [];size = 0
                        with requests.get(item.url, stream=True, timeout=120) as download:
                            download.raise_for_status()
                            for chunk in download.iter_content(65536):
                                size += len(chunk)
                                if size > 5*1024*1024:raise ValueError('Metadata exceeds 5 MiB')
                                chunks.append(chunk)
                        target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(b''.join(chunks))
                    token = response.next_page_token
                    if not token:break
                else:raise ValueError('Output listing exceeds 50 pages')
                entry['identities'] = classify(root,config['expected_hashes'])
                entry['status'] = 'MATCHING_REVIEWED_CE43_METADATA' if any(
                    r['metadata_match'] for r in entry['identities']) else 'NO_MATCHING_CE43_METADATA'
                print(version, entry['status'], 'files:',len(entry['files']), flush=True)
                print('Output names:', [r['name'] for r in entry['files']][:40], flush=True)
            except Exception as error:
                # Do not print exception text: signed download URLs can appear in HTTP errors.
                entry.update(status='PROBE_ERROR', error_type=type(error).__name__)
                print(version, 'PROBE_ERROR', type(error).__name__, flush=True)
            (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    finally:
        (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('No weights/model/scorer/GPU used. A metadata match still needs binary SHA verification.',flush=True)

if __name__ == '__main__':
    import sys
    main(sys.argv[1])
