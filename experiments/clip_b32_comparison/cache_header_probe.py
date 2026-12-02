"""Read bounded H5 metadata/sample rows on CPU; no model, training or TEST."""
import hashlib
import json
from pathlib import Path
import traceback
import zipfile
import numpy as np

FILES = [
    Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/train_visual_features.h5'),
    Path('/kaggle/input/datasets/vuthetam/clip-vit-b32-trainval-v-features-mscoco-14/val_visual_features.h5'),
]
COCO = Path('/kaggle/input/datasets/vuthetam/mscoco-2014/dataset_coco.json')
OUTPUT = Path('/kaggle/working/b32_actual_cache_header_cpu_probe')
MODEL = 'openai/clip-vit-base-patch32'

def plain(value):
    if isinstance(value, bytes):
        return value.decode('utf-8', errors='replace')
    if isinstance(value, np.ndarray):
        return [plain(x) for x in value.reshape(-1)[:64]]
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, (list, tuple)):
        return [plain(x) for x in value[:64]]
    if value is None or isinstance(value, (str, bool, int, float)):
        return value if not isinstance(value, str) else value[:4000]
    return str(value)[:4000]

def attributes(obj):
    keys = list(obj.attrs.keys())
    return {'values': {k: plain(obj.attrs[k]) for k in keys[:64]},
            'total': len(keys), 'truncated': len(keys) > 64}

def inspect(f, expected=None, progress=None):
    emit = progress or (lambda message: None)
    emit('Reading H5 attributes and dataset metadata')
    result = {'root_attributes': attributes(f), 'datasets': {},
              'feature_rows_read': 0, 'encoder_identity_verified': False}
    def visit(name, obj):
        if hasattr(obj, 'shape') and len(result['datasets']) < 64:
            result['datasets'][name] = dict(shape=list(obj.shape), dtype=str(obj.dtype),
                chunks=plain(obj.chunks), compression=plain(obj.compression),
                attributes=attributes(obj))
    f.visititems(visit)
    raw_model = f.attrs.get('model_id', None)
    result['root_model_id_present'] = raw_model is not None
    result['root_model_id_actual'] = plain(raw_model)
    result['root_model_id_matches_required'] = plain(raw_model) == MODEL
    if 'imgids' in f:
        ids = f['imgids']
        if len(ids.shape) == 1 and ids.dtype.kind in 'iu' and ids.shape[0] <= 200000:
            emit('Reading imgids array; not reading full features')
            values = np.asarray(ids[:], dtype=np.int64)
            stored = set(map(int, values))
            result['ids'] = dict(count=len(values), unique=len(stored),
                first=values[:8].tolist(), last=values[-8:].tolist(),
                sha256=hashlib.sha256(values.tobytes()).hexdigest())
            if expected is not None:
                result['id_namespace_checks'] = {}
                for namespace, wanted in expected.items():
                    result['id_namespace_checks'][namespace] = dict(
                        exact_match=stored == wanted and len(values) == len(stored),
                        missing=len(wanted-stored), foreign=len(stored-wanted))
        else:
            result['ids_error'] = 'Unsupported ID shape/type/count; no ID data read'
    if 'features' in f:
        x = f['features']
        result['raw_B32_shape_compatible'] = (len(x.shape) == 3 and x.shape[1:] in ((49,768),(50,768)))
        if len(x.shape) == 3 and 0 < x.shape[0] <= 200000 and np.prod(x.shape[1:]) <= 2000000 and x.dtype.kind == 'f':
            result['feature_samples'] = []
            for row in sorted({0, int(x.shape[0]//2), int(x.shape[0]-1)}):
                emit('Reading feature sample row '+str(row))
                raw = np.asarray(x[row])
                finite = bool(np.isfinite(raw).all())
                stats = raw.astype(np.float64) if finite else None
                result['feature_samples'].append(dict(row=row, shape=list(raw.shape),
                    dtype=str(raw.dtype), finite=finite, all_zero=bool((raw==0).all()),
                    mean=float(stats.mean()) if finite else None,
                    std=float(stats.std()) if finite else None,
                    sha256=hashlib.sha256(np.ascontiguousarray(raw).tobytes()).hexdigest()))
                result['feature_rows_read'] += 1
        else:
            result['feature_sample_note'] = 'Unsupported layout/type/size; no feature data read'
    result['limit'] = 'Shape compatibility and metadata are not independent proof of encoder/revision/preprocessing.'
    return result

def main():
    print('PROBE PROCESS START: importing h5py; CPU only', flush=True)
    import h5py
    OUTPUT.mkdir(parents=True, exist_ok=False)
    report = dict(purpose='CPU cache identity/layout diagnostic', files=[],
                  model_executed=False, training_executed=False, test_opened=False,
                  full_features_copied=False, complete=False)
    try:
        expected = [None, None]
        print('Checking COCO JSON path', flush=True)
        if COCO.is_file():
            print('Reading COCO JSON for ID mapping', flush=True)
            data = COCO.read_bytes()
            images = json.loads(data)['images']
            groups = [[r for r in images if r['split'] in ('train','restval')],
                      [r for r in images if r['split'] == 'val']]
            expected = [{key: {int(r[key]) for r in rows} for key in ('imgid','cocoid')} for rows in groups]
            report['dataset_json_sha256'] = hashlib.sha256(data).hexdigest()
        for path, wanted in zip(FILES, expected):
            item = dict(path=str(path))
            report['files'].append(item)
            try:
                print('Opening H5 read-only:',path,flush=True)
                item['bytes'] = path.stat().st_size
                with h5py.File(path,'r') as f:
                    item.update(inspect(f, wanted, progress=lambda message: print(message,flush=True)))
                print(json.dumps(item, ensure_ascii=False, indent=2), flush=True)
            except Exception:
                item['error'] = traceback.format_exc()
                print(item['error'], flush=True)
            (OUTPUT/'cache_headers.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        report['complete'] = all('error' not in r for r in report['files'])
    except Exception:
        report['error'] = traceback.format_exc()
    finally:
        (OUTPUT/'cache_headers.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        (OUTPUT/'probe_source.py').write_text(Path(__file__).read_text(encoding='utf-8'),encoding='utf-8')
        archive = OUTPUT.with_name(OUTPUT.name+'_review.zip')
        with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
            for p in sorted(OUTPUT.iterdir()):
                z.write(p,p.name)
        print('SEND REVIEW:',archive,'complete:',report['complete'],flush=True)

if __name__ == '__main__':
    main()
