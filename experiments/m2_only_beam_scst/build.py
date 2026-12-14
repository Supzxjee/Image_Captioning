"""Package reviewed baseline SCST with the CE232 M2-only captioner; no models run."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import shutil

P = Path(__file__).resolve().parent
E = P.parent
M = E/'multiseed_completion'
BASE = M/'baseline43_scst_run3_cache'
CE = M/'m2_43_resume1_cache'
PARENT = M/'BASELINE_CE43_V3_BEAM_SCST2_VALID_TEST_2GPU.ipynb'
NAME = 'M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb'
SHA = 'efe20c3b1f76deff965c3f6c7724a5dcacbb2c46f62174dbf99c910f29957bf5'
METHOD = 'm2_only_parallel3_beam_scst_two_epochs_v1'


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def literals(source):
    result = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                result[node.targets[0].id] = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                pass
    return result


def set_literal(source, name, value):
    lines = source.splitlines(keepends=True)
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name)
    return ''.join(lines[:node.lineno-1])+name+' = '+repr(value)+'\n'+''.join(lines[node.end_lineno:])


def replace(source, before, after):
    assert source.count(before) == 1, before[:110]
    return source.replace(before, after, 1)


def build():
    nb = read(PARENT)
    setup = ''.join(nb['cells'][1]['source'])
    v = literals(setup)
    payload = copy.deepcopy(v['SOURCE_PAYLOADS'])
    identity = read(BASE/'identity_rank0.json')
    # Use bytes actually used in the completed baseline v14, not an unrun recipe.
    for name, digest in identity['source_hashes'].items():
        path = BASE/'source'/name
        if path.is_file():
            raw = path.read_bytes()
            assert sha(raw) == digest, name
            payload[name] = raw.decode('utf8')
    ce_sources = read(CE/'source_receipt.json')['sha256']
    for name in ['bank_only_model.py', 'csa_patch_model.py', 'bank_layers.py', 'memory_fusion.py']:
        raw = (CE/'source'/name).read_bytes()
        assert sha(raw) == ce_sources[name], name
        if name != 'bank_only_model.py':
            assert payload[name].replace('\r\n', '\n') == raw.decode('utf8').replace('\r\n', '\n'), name
        payload[name] = raw.decode('utf8')

    # Adapt only model construction, architecture checks, gradient diagnostics and labels.
    train = payload.pop('run_baseline_scst.py').replace('\r\n', '\n')
    train = replace(train, 'from visual_only_model import VisualOnlyCaptioner',
                    'from bank_only_model import BankOnlyCaptioner')
    train = train.replace('from baseline_scst_data import', 'from m2_scst_data import')
    train = replace(train, 'model = VisualOnlyCaptioner(len(words))',
        "model = BankOnlyCaptioner(len(words), ck['model']['core.nouns'], ck['model']['core.verbs'])")
    train = train.replace('29553424', '49239288')
    train = train.replace('baseline_parallel3_beam_scst_two_epochs_v1', METHOD)
    train = train.replace('VALID-selected baseline43 CE best', 'M2-only v232 VALID-selected CE43 best8')
    train = train.replace('Baseline beam SCST', 'M2-only beam SCST').replace('baseline SCST', 'M2-only SCST')
    train = train.replace('Baseline epoch endpoint', 'M2-only epoch endpoint')
    groups = "('core.project', 'core.embedding', 'core.decoder', 'core.head')"
    expanded_groups = "('core.project', 'core.noun_agg', 'core.verb_agg', 'core.object1', 'core.object2', 'core.relation', 'core.embedding', 'core.decoder', 'core.head')"
    train = replace(train, groups, expanded_groups)
    train = replace(train, "['core.project','core.embedding','core.decoder','core.head']",
                          "['core.project','core.noun_agg','core.verb_agg','core.object1','core.object2','core.relation','core.embedding','core.decoder','core.head']")
    payload['run_m2_scst.py'] = train

    # Reuse the dynamic baseline transport/lock with strict M2 state validation.
    data = payload.pop('baseline_test_data.py').replace('\r\n', '\n')
    data = data.replace('baseline', 'M2-only').replace("METHOD='matched_visual_parallel3_xe10_v1'", "METHOD='bank_only_parallel3_xe10_v1'")
    start = data.index("    names=ck['model'];prefixes=")
    end = data.index('    return lock()', start)
    data = data[:start]+'''    names=ck['model']
    prefixes=('core.project.','core.noun_agg.','core.verb_agg.','core.object1.',
              'core.object2.','core.relation.','core.embedding.','core.decoder.','core.head.')
    wanted=dict(method=METHOD,seed=43,semantic_conditioning=True,image_specific_prompts=False,
                epochs=10,global_batch=32,decoder_layers=3,dropout=.2,sharing=False)
    if any(B['identity'].get(k)!=v for k,v in wanted.items()):raise ValueError('Wrong M2 CE identity')
    if (len(names)!=166 or any(not (n in ('core.nouns','core.verbs') or n.startswith(prefixes)) for n in names)
            or any(not any(n.startswith(prefix) for n in names) for prefix in prefixes)):
        raise ValueError('Need M2/core states only; no M3 or visual-only model')
    for name,shape in [('core.nouns',(5269,512)),('core.verbs',(1594,512)),('core.embedding.weight',(10000,512))]:
        if tuple(names[name].shape)!=shape:raise ValueError('Wrong M2 shape: '+name)
''' + data[end:]
    # This helper's prepare() is not the full-cache stage, but keep it coherent.
    data = data.replace("if cfg.get('semantic') or not cfg.get('matched_M2-only'):",
                        "if cfg.get('semantic') or not cfg.get('bank_only'):")
    data = data.replace("if cfg.get('semantic') or not cfg.get('matched_baseline'):",
                        "if cfg.get('semantic') or not cfg.get('bank_only'):")
    # Accept both observed CUDA wheels as in the successful baseline recovery.
    data = data.replace('runtime_policy=shared.runtime_policy', '''def runtime_policy(training,current):
    allowed=('2.11.0+cu128','2.11.0+cu130')
    if training not in allowed or current not in allowed:
        raise RuntimeError('Unreviewed CUDA Torch build; preserve logs, do not reinstall Torch blindly')
    return dict(training_torch=training,inference_torch=current,cuda_wheel_changed=training!=current,
                policy='Observed CUDA wheels; strict weights and GPU beam path checks required',
                bitwise_cross_build_equivalence_established=False)''')
    payload['m2_test_data.py'] = data
    scst_data = payload.pop('baseline_scst_data.py').replace('\r\n', '\n')
    scst_data = scst_data.replace('import baseline_test_data as baseline', 'import m2_test_data as baseline')
    scst_data = scst_data.replace('baseline_cache_binding.json', 'm2_cache_binding.json')
    scst_data = scst_data.replace('baseline_checkpoint_sha256', 'm2_checkpoint_sha256')
    scst_data = scst_data.replace('baseline evaluation contract', 'M2-only evaluation contract')
    payload['m2_scst_data.py'] = scst_data
    full_data = payload['full_epoch_data.py'].replace('\r\n', '\n')
    full_data = replace(full_data, 'from visual_only_model import VisualOnlyContext as SemanticContext',
                                  'from bank_only_model import BankOnlyContext as SemanticContext')
    payload['full_epoch_data.py'] = full_data
    evaluator = payload['run_csa_per_caption_test.py'].replace('\r\n', '\n')
    evaluator = evaluator.replace('import baseline_scst_data as module', 'import m2_scst_data as module')
    evaluator = evaluator.replace('from visual_only_model import VisualOnlyCaptioner,VisualOnlyContext',
                                 'from bank_only_model import BankOnlyCaptioner,BankOnlyContext')
    evaluator = replace(evaluator, 'model=VisualOnlyCaptioner(len(words));context=VisualOnlyContext',
        "model=BankOnlyCaptioner(len(words),ck['model']['core.nouns'],ck['model']['core.verbs']);context=BankOnlyContext")
    evaluator = evaluator.replace('baseline_parallel3_beam_scst_two_epochs_v1', METHOD)
    evaluator = evaluator.replace('BASELINE_BEAM_SCST_TEST5000_COMPLETE', 'M2_ONLY_BEAM_SCST_TEST5000_COMPLETE')
    payload['run_csa_per_caption_test.py'] = evaluator
    payload.pop('visual_only_model.py')

    for name, value in [('SOURCE_VERSION', 'ducanh3/notebook7bc83c4c76/232'),
                        ('SOURCE_PAYLOADS', payload),
                        ('SOURCE_SHA256', {n:sha(s.encode('utf8')) for n,s in payload.items()}),
                        ('EXPECTED_CE_HASHES', ce_sources)]:
        setup = set_literal(setup, name, value)
    setup = setup.replace('Whole completed Baseline CE43 output', 'Whole completed M2 CE43 v232 output')
    setup = setup.replace('previous baseline-SCST output', 'previous M2-only SCST output')
    setup = setup.replace('baseline_parallel3_seed43_beam_scst2_', 'm2_only_v232_seed43_beam_scst2_')
    setup = setup.replace("prefix='baseline-beam-scst-'", "prefix='m2-only-beam-scst-'")
    setup = setup.replace('user reports29GPUh', 'same stop cap as baseline; preserve output and resume if necessary')
    setup = replace(setup, 'cfg=dict(semantic=True,matched_baseline=True,',
                           'cfg=dict(semantic=False,matched_baseline=False,bank_only=True,')

    body = ''.join(nb['cells'][3]['source'])
    body = body.replace("bind(prior,'matched_visual_parallel3_xe10_v1'", "bind(prior,'bank_only_parallel3_xe10_v1'")
    body = body.replace('1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc', SHA)
    body = body.replace('reviewed CE43 v3 best epoch8', 'reviewed M2-only v232 CE43 best epoch8')
    body = body.replace('from baseline_test_data import', 'from m2_test_data import')
    body = body.replace('from baseline_scst_data import', 'from m2_scst_data import')
    body = body.replace('run_baseline_scst.py', 'run_m2_scst.py')
    body = body.replace('Exact CE43 baseline metadata', 'Exact M2-only v232 CE43 metadata')
    runtime_anchor = "    shutil.copyfile(OUTPUT/'cuda_runtime.json',OUTPUT/'training_runtime.json')"
    body = replace(body, runtime_anchor, runtime_anchor+'''
    from m2_test_data import runtime_policy
    ce_runtime=binding['identity']['software']['torch']
    now_runtime=json.loads((OUTPUT/'training_runtime.json').read_text())['torch_version']
    policy=runtime_policy(ce_runtime,now_runtime)
    (OUTPUT/'CE_to_SCST_runtime_policy.json').write_text(json.dumps(policy,indent=2))
    print('CE to SCST CUDA runtime policy PASS:',policy,flush=True)
''')
    body = body.replace('29553424', '49239288').replace('Baseline preflight', 'M2-only preflight')
    body = body.replace('BASELINE_BEAM_SCST_TEST5000_COMPLETE', 'M2_ONLY_BEAM_SCST_TEST5000_COMPLETE')
    body = body.replace('BASELINE_BEAM_SCST2_VALID_TEST_COMPLETE', 'M2_ONLY_BEAM_SCST2_VALID_TEST_COMPLETE')
    body = body.replace("comparison='Full seed43; same SCST recipe and seed; different architecture/capacity'",
        "comparison='Baseline seed43 v14/v18; same SCST recipe and seed; M2 retained, M3 absent'")
    # Epoch exports are preserved even if an optional CPU metric fails.
    intro = '''# M2-only v232 seed43 → 2 epoch beam SCST + VALID/TEST

GPU **T4 x2**, Internet ON; bật Kaggle Secret **codex** hoặc **KAGGLE_API_TOKEN** có quyền đọc `ducanh3/notebook7bc83c4c76/232`.

Nguồn đã điền: CE seed43 đủ10epoch, **best epoch8** SHA `efe20c3b…`. Strict metadata/SHA/model state, không lấy latest hoặc Full có M3. **M1/M2 + decoder, không M3.** Véc-tơ ngân hàng lấy từ checkpoint; không cần gắn Dataset bank/prompt riêng.

Ba Dataset cần gắn:
1. `ducanh3/csa-scst-full-karpathy-cache-v1`
2. `ducanh2403/visual-cache`
3. `vuthetam/mscoco-2014`

Cấu hình giống baseline seed43: internal seed4342, hai epoch7082updates,113287ảnh/epoch, global32/local4/accum4/2GPU, beam5/max20, FP32, noTF32, Adam4e-6/betas(.9,.99), mean5CIDEr-D reward baseline, khôngCE/khôngobjectreward/khôngclipgradient. Preflight discard rồi nạp lại CEbest để train.

Chấm VALID sau hai endpoint và TEST ở epoch2 cố định; lưu năm beam và caption. **Không rerank** trong lượt này. Giữ nguyên optimizer/RNG giữa epoch1/2. Không chọn endpoint theo TEST.

`WALL_HOURS=10` như notebook baseline, là giới hạn dừng gồm chuẩn bị/train/chấm, không phải ETA/quota. Nếu hết giờ, checkpoint100updates/gầncap được giữ; gửi reviewZIP để chuẩn bị resume API đúng version. Không xóa Output. Có thể dùng whole prior SCST output qua `RESUME_ROOT` với RUN_TAG mới.

Giữ toàn bộ Output, đặc biệt `checkpoint.bin`, `epoch1/`, `epoch2/`, `source/`, `input_source/`, receipt và log. Gửi `m2_only_v232_seed43_beam_scst2_run1_review.zip` sau chạy. Kiểm tra local chỉ static/stdlib; chưa chạy GPU/model/scorer.
'''
    for i, text in [(0,intro), (1,setup), (3,body)]:
        nb['cells'][i]['source'] = text.splitlines(keepends=True)
    for i, cell in enumerate(nb['cells']):
        if cell['cell_type'] == 'code':
            cell['execution_count'] = None
            cell['outputs'] = []
            for sep in ('', '\n'):
                compile(sep.join(cell['source']), f'cell{i}', 'exec')
    for name, source in payload.items():
        if name.endswith('.py'):
            compile(source, name, 'exec')
    raw = (json.dumps(nb,ensure_ascii=False,indent=1)+'\n').encode('utf8')
    assert len(raw) < 1_000_000
    (P/NAME).write_bytes(raw)
    shutil.copy2(P/NAME, Path('C:/Users/leduc/Downloads')/NAME)
    manifest = dict(notebook=NAME,bytes=len(raw),sha256=sha(raw),CE_version='ducanh3/notebook7bc83c4c76/232',
        CE_checkpoint_sha256=SHA,CE_training_sources=ce_sources,
        baseline_reference='ducanh2403/baseline-ce-seed43-fresh-ce10/14',
        baseline_identity_sha256=sha((BASE/'identity_rank0.json').read_bytes()),
        baseline_training_source_hashes=identity['source_hashes'],
        payload_sha256={n:sha(s.encode('utf8')) for n,s in payload.items()},
        baseline_recipe={k:identity[k] for k in ['epochs','train_images','global_batch','local_microbatch',
            'accumulation','beams','maximum','denominator','baseline','mode','CE_weight','gradient_clipping',
            'optimizer','learning_rate','betas','eps','weight_decay','seed','XE_seed','order','precision','TF32']},
        model_parameters=49239288,model_run=False,scorer_run=False)
    (P/'BUILD.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    print('Built', NAME, len(raw), 'bytes; no model execution')


if __name__ == '__main__':
    build()
