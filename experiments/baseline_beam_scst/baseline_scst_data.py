"""Reuse sealed visual patches/rewards; bind evaluation to the visual baseline."""
import hashlib
import json
from pathlib import Path
from real_bank_data import read, save, sha
import test199_data as shared
import baseline_test_data as baseline
from contracts import SOURCE_SHA

CHECKPOINT_SHA = SOURCE_SHA
VERSION = baseline.VERSION
runtime_policy = baseline.runtime_policy
checkpoint = baseline.checkpoint
validate_checkpoint_state = baseline.validate_checkpoint_state
_cfg = None


def configure_valid(cfg):
    global _cfg
    if sha(cfg['dataset_json']) != shared.DATA_SHA:
        raise ValueError('Changed Karpathy metadata')
    if cfg.get('split', 'val') not in ('val', 'test'):
        raise ValueError('Only VALID/TEST evaluation')
    _cfg = cfg


def lock():
    if _cfg is None:
        raise ValueError('Configure split before locking')
    value = baseline.lock()
    split = _cfg.get('split', 'val')
    ids = sorted(int(r['cocoid']) for r in read(_cfg['dataset_json'])['images'] if r['split'] == split)
    if len(ids) != 5000 or len(set(ids)) != 5000:
        raise ValueError('Need exactly5000 unique split IDs')
    if split == 'test' and ids != value['expected_test_ids']:
        raise ValueError('Changed archived TEST IDs')
    value.update(expected_test_ids=ids, split=split,
                 test_id_sha256=hashlib.sha256(json.dumps(ids,separators=(',',':')).encode()).hexdigest())
    return value


def validate_lock(value):
    expected = lock()
    for key in ('source_version','checkpoint_sha256','epoch','updates','method','seed',
                'expected_test_ids','test_id_sha256','beam_width','max_new_tokens',
                'length_normalization','reranking','split'):
        if value.get(key) != expected[key]:
            raise ValueError('Changed baseline evaluation contract: '+key)
    return value


def bind_valid(cfg):
    configure_valid(cfg)
    out = Path(cfg['output'])
    old = read(out/'test_lock.json')
    expected = lock()
    if (old['checkpoint_sha256'] != 'b0c5bde0921a4c828ac094b264f502654224aa9365ee40cdce1c15c82fe9aeef'
            or old['expected_test_ids'] != expected['expected_test_ids']
            or old['beam_width'] != 5 or old['max_new_tokens'] != 20
            or old['length_normalization'] or old['reranking']):
        raise ValueError('Wrong original frozen VALID cache')
    gold = read(Path(__file__).with_name('SMOKE_SOURCE.json'))
    if sha(out/'vocabulary.json') != gold['vocabulary_sha256']:
        raise ValueError('Changed common TRAIN vocabulary')
    save(out/'original_cached_lock.json', old)
    receipt = read(out/'stage_receipt.json')
    receipt['method'] = baseline.METHOD
    save(out/'stage_receipt.json', receipt)
    save(out/'test_lock.json', dict(expected, checkpoint=cfg['checkpoint_root'],
        stage_receipt_sha256=sha(out/'stage_receipt.json')))
    save(out/'baseline_cache_binding.json', dict(original_checkpoint_sha256=old['checkpoint_sha256'],
        baseline_checkpoint_sha256=SOURCE_SHA, feature_reward_reference_bytes_changed=False,
        semantic_arrays_used_by_model=False, vocabulary_sha256=sha(out/'vocabulary.json')))


def prepare_test(cfg):
    configure_valid(cfg)
    shared.prepare(cfg, locked=lock(), weight_path=checkpoint(cfg['checkpoint_root']))
    receipt = read(Path(cfg['output'])/'stage_receipt.json')
    receipt['method'] = baseline.METHOD
    save(Path(cfg['output'])/'stage_receipt.json', receipt)
    saved = read(Path(cfg['output'])/'test_lock.json')
    saved['stage_receipt_sha256'] = sha(Path(cfg['output'])/'stage_receipt.json')
    save(Path(cfg['output'])/'test_lock.json', saved)


def load(cfg, verify=True):
    configure_valid(cfg)
    values = shared.load(cfg, verify=verify, validator=validate_lock)
    if values[2].get('method') != baseline.METHOD:
        raise ValueError('Evaluation stage not rebound to baseline')
    return values
