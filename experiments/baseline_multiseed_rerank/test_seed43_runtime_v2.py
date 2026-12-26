"""Stdlib metadata fixtures only; no checkpoint/model/Torch/scorer execution."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile

P = Path(__file__).resolve().parent
R = P.parents[1]
receipt = json.loads((P / 'RUNTIME_V2_BUILD.json').read_bytes())
old = json.loads((P / 'BASELINE_CE_SEED43_TEST5000_RERANK_2GPU.ipynb').read_bytes())
original_manifest = json.loads((P / 'BUILD.json').read_bytes())
for name, entry in original_manifest.items():
    assert hashlib.sha256((P / name).read_bytes()).hexdigest() == entry['sha256']
assert receipt['parent_sha256'] == original_manifest['BASELINE_CE_SEED43_TEST5000_RERANK_2GPU.ipynb']['sha256']
raw = (P / receipt['notebook']).read_bytes()
assert len(raw) == receipt['bytes'] < 1000000
assert hashlib.sha256(raw).hexdigest() == receipt['sha256']
assert raw == Path(receipt['path']).read_bytes()
new = json.loads(raw)


def val(source, name):
    return ast.literal_eval(next(n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
                                and getattr(n.targets[0], 'id', '') == name))


s, prior = [''.join(nb['cells'][1]['source']) for nb in (new, old)]
payload, original = [val(x, 'SOURCE_PAYLOADS') for x in (s, prior)]
assert set(payload) - set(original) == {'baseline43_runtime.py'}
assert {k for k in original if original[k] != payload[k]} == {'baseline_test_data.py'}
assert new['cells'][2:] == old['cells'][2:]
assert val(s, 'SOURCE_VERSION') == 'ducanh2403/baseline-ce-seed43-fresh-ce10/3'
assert val(s, 'EXPECTED_CE_HASHES') == val(prior, 'EXPECTED_CE_HASHES')
assert val(s, 'WALL_HOURS') == 4 and val(s, 'SEED') == 43
assert "OUTPUT=Path('/kaggle/working/baseline_ce_seed43_test5000_rerank_runtime_v2_run1')" in s
for cell in new['cells']:
    if cell['cell_type'] == 'code':
        for sep in ['', '\n']:
            compile(sep.join(cell['source']), 'cell', 'exec')
for name, code in payload.items():
    assert hashlib.sha256(code.encode()).hexdigest() == val(s, 'SOURCE_SHA256')[name]
    if name.endswith('.py'):
        compile(code, name, 'exec')
ns = {}
exec(compile(payload['baseline43_runtime.py'], 'baseline43_runtime', 'exec'), ns)
cache = R / 'experiments/multiseed_completion/baseline43_review_cache'
identity = json.loads((cache / 'identity.json').read_bytes())
best = json.loads((cache / 'best_receipt.json').read_bytes())
binding = dict(identity=identity, epoch=best['epoch'], sha256=best['sha256'])
assert identity['software']['torch'] == '2.11.0+cu130'
# Reproduce the inherited guard failure with only its function, without imports.
node = next(n for n in ast.parse(original['test199_data.py']).body
            if isinstance(n, ast.FunctionDef) and n.name == 'runtime_policy')
legacy = {}
exec(compile(ast.Module(body=[node], type_ignores=[]), 'legacy_runtime_only', 'exec'), legacy)
try:
    legacy['runtime_policy']('2.11.0+cu130', '2.11.0+cu130')
    raise AssertionError('Legacy failure not reproduced')
except RuntimeError:
    pass
for current in ['2.11.0+cu128', '2.11.0+cu130']:
    result = ns['bound_runtime_policy'](binding, '2.11.0+cu130', current)
    assert result['training_torch'] == '2.11.0+cu130' and result['inference_torch'] == current
    assert result['cuda_wheel_changed'] == (current != '2.11.0+cu130')
    assert result['bitwise_cross_build_equivalence_established'] is False
negative_cases = []
for current in ['2.11.0+cpu', '2.11.0', '2.12.0+cu130', '2.10.0+cu130']:
    negative_cases.append((binding, '2.11.0+cu130', current))
negative_cases.append((binding, '2.11.0+cu128', '2.11.0+cu130'))
for key, value in [('seed', 44), ('method', 'foreign')]:
    bad = copy.deepcopy(binding)
    bad['identity'][key] = value
    negative_cases.append((bad, '2.11.0+cu130', '2.11.0+cu130'))
for key, value in [('epoch', 9), ('sha256', 'foreign')]:
    bad = copy.deepcopy(binding)
    bad[key] = value
    negative_cases.append((bad, '2.11.0+cu130', '2.11.0+cu130'))
for args in negative_cases:
    try:
        ns['bound_runtime_policy'](*args)
        raise AssertionError('Foreign runtime or identity accepted')
    except RuntimeError:
        pass
# Execute just the prior-download reuse snippet, with a temporary path provider.
tree = ast.parse(s)
nodes = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == '_prior_source')
         or (isinstance(n, ast.If) and '_prior_source.is_dir()' in ast.unparse(n.test))]
assert len(nodes) == 2
snippet = compile(ast.Module(body=nodes, type_ignores=[]), 'cached_source_selection', 'exec')
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    for supplied, exists, wanted in [('', True, str(root)), ('manual-root', True, 'manual-root'), ('', False, '')]:
        target = root if exists else root / 'missing'
        scope = dict(Path=lambda _: target, CHECKPOINT_ROOT=supplied)
        exec(snippet, scope)
        assert scope['CHECKPOINT_ROOT'] == wanted
checks = dict(passed=True, syntax_two_readers=True, hashes_and_Downloads=True,
              real_CE43_training_cuda130_confirmed=True, inherited_guard_failure_reproduced=True,
              accepted_exact_cuda128_cuda130_inference=True, negative_cases=len(negative_cases),
              old_model_scorer_selector_payloads_unchanged=True, original_notebooks_unchanged=True,
              existing_strict_state_and_GPU_beam_checks_unchanged=True, prior_CE_output_reuse=True,
              Torch_imported=('torch' in sys.modules), models_executed=False, CUDA_executed=False)
assert not checks['Torch_imported']
(P / 'RUNTIME_V2_CHECKS.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
print(json.dumps(checks, indent=2))
