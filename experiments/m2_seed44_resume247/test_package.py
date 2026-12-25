import json,ast,hashlib,tempfile,importlib.util
from pathlib import Path
from unittest.mock import patch
P=Path(__file__).resolve().parent;R=P.parents[1]
spec=importlib.util.spec_from_file_location('transport',P/'transport.py');t=importlib.util.module_from_spec(spec);spec.loader.exec_module(t)
root=R/'.git/seed44_247_recovery/download/m2_only_bank_alignment_seed44_full10'
receipt=json.loads((root/'checkpoint_receipt.json').read_text());raw=(root/'training.jsonl').read_bytes()
prefix,tail=t.log_prefix(raw,164500,receipt['training_log_sha256']);assert tail==3
assert hashlib.sha256(prefix).hexdigest()==receipt['training_log_sha256']
assert t.log_prefix(prefix,164500,receipt['training_log_sha256'])==(prefix,0)
try:t.log_prefix(raw.replace(b'1.99',b'2.99'),164500,'0'*64);raise AssertionError('corrupt log accepted')
except ValueError:pass
with tempfile.TemporaryDirectory() as tmp:
 base=Path(tmp);prior=base/'prior';prior.mkdir();out=base/'out';out.mkdir();scratch=base/'scratch';scratch.mkdir()
 for name in ['checkpoint_receipt.json','progress.json']:(prior/name).write_bytes((root/name).read_bytes())
 (prior/'training.jsonl').write_bytes(raw);(prior/'checkpoint.bin').write_bytes(b'metadata fixture, not weights')
 with patch.object(t,'digest',return_value=t.LATEST):aligned=t.stage(prior,scratch,out,link_weights=False)
 assert (prior/'training.jsonl').read_bytes()==raw and (aligned/'training.jsonl').read_bytes()==prefix
 assert (out/'resume_log_audit/training_full_original.jsonl').read_bytes()==raw
 assert json.loads((out/'resume_log_alignment.json').read_text())['trailing_unsaved_log_records']==3
n=json.loads((P/'M2_CE_SEED44_RESUME_V247_API_2GPU.ipynb').read_bytes());tree=ast.parse(''.join(n['cells'][1]['source']))
def val(k):return ast.literal_eval(next(x.value for x in tree.body if isinstance(x,ast.Assign) and getattr(x.targets[0],'id','')==k))
assert val('SEED')==44 and val('WALL_HOURS')==6 and val('SOURCE_VERSION')=='ducanh3/notebook7bc83c4c76/247'
assert val('RUN_TAG')=='resume247';payload=val('SOURCE_PAYLOADS');expected=json.loads((root/'source_receipt.json').read_text())['sha256']
assert val('SOURCE_SHA256')==expected
for name,s in payload.items():
 assert hashlib.sha256(s.encode()).hexdigest()==expected[name]
 if name.endswith('.py'):compile(s,name,'exec')
for c in n['cells']:
 if c['cell_type']=='code':
  for sep in ['', '\n']:compile(sep.join(c['source']),'cell','exec')
assert val('TRANSPORT_SOURCE')==(P/'transport.py').read_text(encoding='utf-8')
assert 'optimizer.load_state_dict' in payload['run_csa_full.py'] and 'random.setstate' in payload['run_csa_full.py']
checks=dict(passed=True,syntax_two_readers=True,training_payload_hashes_identical=True,
 real_log_prefix_receipt_match=True,trailing_records_preserved=tail,corrupt_prefix_rejected=True,
 overlay_original_unchanged_mock=True,exact_source_seed_cap=True,Torch_imported=False,model_executed=False,weights_downloaded=False)
(P/'CHECKS.json').write_text(json.dumps(checks,indent=2));print(checks)
