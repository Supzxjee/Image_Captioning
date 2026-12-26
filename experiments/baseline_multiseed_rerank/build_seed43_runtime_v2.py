"""Patch only CE43 bound runtime metadata policy and fresh wrapper output."""
import ast
import hashlib
import json
from pathlib import Path
import shutil

P = Path(__file__).resolve().parent
OLD = 'BASELINE_CE_SEED43_TEST5000_RERANK_2GPU.ipynb'
NEW = 'BASELINE_CE_SEED43_TEST5000_RERANK_RUNTIME_V2_2GPU.ipynb'


def val(source, name):
    return ast.literal_eval(next(n.value for n in ast.parse(source).body if isinstance(n, ast.Assign)
                                and getattr(n.targets[0], 'id', '') == name))


nb = json.loads((P / OLD).read_bytes())
s = ''.join(nb['cells'][1]['source'])
payload = val(s, 'SOURCE_PAYLOADS')
payload['baseline43_runtime.py'] = (P / 'baseline43_runtime.py').read_text(encoding='utf-8')
anchor = "METHOD='matched_visual_parallel3_xe10_v1';runtime_policy=shared.runtime_policy"
assert anchor in payload['baseline_test_data.py']
payload['baseline_test_data.py'] = payload['baseline_test_data.py'].replace(anchor, """METHOD='matched_visual_parallel3_xe10_v1'
from baseline43_runtime import bound_runtime_policy
def runtime_policy(training,current):
    return bound_runtime_policy(BIND,training,current)""")
head = s.split('\nSOURCE_PAYLOADS = ', 1)[0]
head = head.replace("OUTPUT=Path('/kaggle/working/baseline_ce_seed43_test5000_rerank_run1')",
                    "OUTPUT=Path('/kaggle/working/baseline_ce_seed43_test5000_rerank_runtime_v2_run1')")
anchor = 'WALL_HOURS=4\n'
assert anchor in head
head = head.replace(anchor, """# Reuse only whole CE output downloaded by the failed run, if still present.
_prior_source=Path('/kaggle/working/baseline_ce_seed43_test5000_rerank_run1/input_source')
if not CHECKPOINT_ROOT and _prior_source.is_dir():CHECKPOINT_ROOT=str(_prior_source)
WALL_HOURS=4
""")
hashes = {name:hashlib.sha256(code.encode()).hexdigest() for name,code in payload.items()}
nb['cells'][1]['source'] = (head + '\nSOURCE_PAYLOADS = ' + repr(payload) + '\nSOURCE_SHA256 = ' + repr(hashes) + '\n').splitlines(True)
nb['cells'][0]['source'] = '''# Baseline CE43 — TEST top1 + rerank · RUNTIME V2

Sửa guard kế thừa: CE43 v3 best8 đã train bằng Torch2.11.0+cu130, không phải cu128. Giữ đúng checkpoint SHA1014204e…, seed43, strictweights và GPU beam-path checks. Chỉ chấp nhận inference Torch2.11.0 CUDA128/130. Không cài lại Torch, không train lại hoặc đổi decoding/rerank.

T4×2, Internet; ba Dataset `visual-cache`, `mscoco-2014` có JSON/JPEG và `objectdetectionecache`. Nguồn `ducanh2403/baseline-ce-seed43-fresh-ce10/3` giữ nguyên. Nếu full CE output từ lượt lỗi còn ở Working, dùng lại tự động; nếu không, dùng Secret có quyền đọc nguồn hoặc điền CHECKPOINT_ROOT tới whole CE output.

Output mới: `baseline_ce_seed43_test5000_rerank_runtime_v2_run1`. Run All, gửi review ZIP kèm Save Version, giữ toàn Output. Chỉ static/metadata/mock PASS trên host; GPU/model/scorer chờ user chạy. Không chạy lại seed44 đã hoàn tất.
'''.splitlines(True)
for cell in nb['cells']:
    if cell['cell_type'] == 'code':
        cell['execution_count'] = None
        cell['outputs'] = []
        for sep in ['', '\n']:
            compile(sep.join(cell['source']), 'cell', 'exec')
for name, code in payload.items():
    if name.endswith('.py'):
        compile(code, name, 'exec')
raw = json.dumps(nb, ensure_ascii=False, indent=1).encode()
assert len(raw) < 1000000
(P / NEW).write_bytes(raw)
target = Path.home() / 'Downloads' / NEW
shutil.copy2(P / NEW, target)
receipt = dict(notebook=NEW, path=str(target), bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
               source_sha256=hashes, parent_sha256=hashlib.sha256((P / OLD).read_bytes()).hexdigest(),
               status='PREPARED_STATIC_ONLY', changed_payloads=['baseline_test_data.py', 'baseline43_runtime.py'])
(P / 'RUNTIME_V2_BUILD.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps({k:v for k,v in receipt.items() if k!='source_sha256'}, ensure_ascii=False, indent=2))
