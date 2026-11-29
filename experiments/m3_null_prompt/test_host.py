"""Host-only static/NumPy/mock checks. Never import Torch, a model or scorer."""
import ast
import builtins
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import symtable
import sys
import tempfile
import time
import traceback
from types import ModuleType
import unittest
from unittest.mock import patch
import zipfile
import numpy as np
from make_notebook import HERE,NAME,PARENT,literals


def load_metadata_module(helper_source):
    helper=ModuleType('real_bank_data')
    helper.__file__=str(HERE/'real_bank_data.py')
    exec(compile(helper_source,'inherited-metadata-helper','exec'),helper.__dict__)
    with patch.dict(sys.modules,{'real_bank_data':helper}):
        spec=importlib.util.spec_from_file_location('pilot_data_host',HERE/'pilot_data.py')
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb=json.loads((HERE/NAME).read_text(encoding='utf-8'))
        cls.values=literals(''.join(cls.nb['cells'][1]['source']))
        cls.payload=cls.values['SOURCE_PAYLOADS'];cls.data=load_metadata_module(cls.payload['real_bank_data.py'])

    def test_notebook_and_every_python_payload_compile_and_hash(self):
        for i,cell in enumerate(self.nb['cells']):
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),f'cell{i}','exec')
                self.assertIsNone(cell['execution_count']);self.assertEqual(cell['outputs'],[])
        for name,source in self.payload.items():
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),self.values['SOURCE_SHA256'][name])
            if name.endswith('.py'):compile(source,name,'exec')
        parent=literals(''.join(json.loads(PARENT.read_text(encoding='utf-8'))['cells'][1]['source']))['TRAIN_PAYLOADS']
        manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
        for name in manifest['inherited_unchanged']:self.assertEqual(self.payload[name],parent[name])

    def test_notebook_globals_and_worker_import_closure(self):
        combined='\n'.join(''.join(c['source']) for c in self.nb['cells'] if c['cell_type']=='code')
        symbols=symtable.symtable(combined,'nb','exec')
        bound={s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}|set(vars(builtins))|{'__name__'}
        def check(scope):
            for s in scope.get_symbols():
                if s.is_global() and s.is_referenced():self.assertIn(s.get_name(),bound)
            for child in scope.get_children():check(child)
        check(symbols)
        local={Path(n).stem for n in self.payload if n.endswith('.py') and '/' not in n}
        standard=set(sys.stdlib_module_names)|{'numpy','torch','pycocoevalcap','nltk','pattern','future'}
        for name in ('run_pilot.py','score_pilot.py','null_attention.py','pilot_data.py','full_epoch_data.py','speed_candidate.py'):
            for node in ast.walk(ast.parse(self.payload[name])):
                if isinstance(node,ast.ImportFrom) and node.module:
                    self.assertIn(node.module.split('.')[0],local|standard)
                elif isinstance(node,ast.Import):
                    for alias in node.names:self.assertIn(alias.name.split('.')[0],local|standard)

    def test_fixed_source_and_no_test_ddp_or_reward_training(self):
        self.assertEqual(self.values['SOURCE_VERSION'],self.data.VERSION)
        self.assertEqual(self.values['CHECKPOINT_SHA'],self.data.CHECKPOINT_SHA)
        self.assertEqual(self.values['SECRET_NAMES'],('codex','KAGGLE_API_TOKEN'))
        self.assertEqual(self.values['WALL_HOURS'],2.5)
        worker=self.payload['run_pilot.py']
        self.assertNotIn('init_process_group(',worker);self.assertNotIn('DistributedDataParallel(',worker)
        self.assertNotIn('train_beams(',worker);self.assertIn('F.cross_entropy(',worker)
        self.assertIn('model.requires_grad_(False)',worker);self.assertIn('frozen_before!=frozen_after',worker)
        main=''.join(self.nb['cells'][3]['source'])
        self.assertIn('beam_scst_epoch2_seed43_v199_run1/pilot_checkpoint[.]bin$',main)
        self.assertLess(main.index("phase='preflight'"),main.index("phase='paired_adaptation'"))
        self.assertLess(main.index("phase='scorer_environment'"),main.index("phase='paired_adaptation'"))
        self.assertNotIn('PROMPT_TEST_ROOT',self.values)

    def test_cohort_determinism_identity_and_split_rejection(self):
        train=np.arange(113287);valid=np.arange(200000,205000)
        a=self.data.cohorts(train,valid);b=self.data.cohorts(train,valid)
        self.assertEqual(a,b);self.assertEqual(len(a['train_ids']),16000);self.assertEqual(len(a['valid_ids']),1000)
        a['sha256']=self.data.digest(a);self.data.validate_cohort(a)
        changed=copy.deepcopy(a);changed['train_ids'][0]=-1
        with self.assertRaises(ValueError):self.data.validate_cohort(changed)
        with self.assertRaises(ValueError):self.data.cohorts(train,np.arange(5000))
        with self.assertRaises(ValueError):self.data.cohorts(np.zeros(113287,dtype=int),valid)

    def test_exact_checkpoint_selection_not_latest_or_wrong_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);file=root/'pilot_checkpoint.bin';file.write_bytes(b'metadata fixture, not weights')
            with patch.object(self.data,'sha',return_value='wrong'):
                with self.assertRaises(ValueError):self.data.checkpoint_file(root)
            with patch.object(self.data,'sha',return_value=self.data.CHECKPOINT_SHA):
                self.assertEqual(self.data.checkpoint_file(root),file)
                other=root/'nested';other.mkdir();(other/'pilot_checkpoint.bin').write_bytes(b'fixture')
                with self.assertRaises(ValueError):self.data.checkpoint_file(root)

    def test_numpy_null_rejection_singleton_bias_and_padded_slots(self):
        # Independent tiny attention arithmetic; this is not executing neural model code.
        def attention(logits,value,allowed,null,bias):
            real=np.where(allowed,logits,-np.inf)
            scores=np.concatenate((real,np.asarray([null])))
            probability=np.exp(scores-scores.max());probability/=probability.sum()
            return probability[:-1]@value+(1-probability[-1])*bias,probability[-1]
        value=np.array([[2.,4.],[900.,-300.]])
        out,p=attention(np.array([0.,100.]),value,np.array([True,False]),0.,np.array([.4,.8]))
        np.testing.assert_allclose(out,[1.2,2.4]);self.assertAlmostEqual(p,.5)
        empty,p=attention(np.array([2.,3.]),value,np.array([False,False]),-4.,np.array([.4,.8]))
        np.testing.assert_array_equal(empty,[0.,0.]);self.assertEqual(p,1.)
        reject,p=attention(np.array([0.,100.]),value,np.array([True,False]),10000.,np.array([.4,.8]))
        np.testing.assert_array_equal(reject,[0.,0.]);self.assertEqual(p,1.)
        noisy=value.copy();noisy[1]=[10000.,-10000.]
        np.testing.assert_array_equal(out,attention(np.array([0.,-100.]),noisy,np.array([True,False]),0.,np.array([.4,.8]))[0])
        # Merely appending zero V leaves a conventional output bias nonzero.
        naive=np.array([.4,.8]);self.assertGreater(np.linalg.norm(naive-reject),0)

    def test_neural_guards_and_bias_fix_are_packaged_not_run(self):
        module=self.payload['null_attention.py'];worker=self.payload['run_pilot.py']
        self.assertIn('(1-mass.mean(1))[...,None]*a.out_proj.bias',module)
        self.assertIn('self.null_bias[None,:,None,None]',module)
        self.assertIn('torch.full((8,),-4.',module)
        self.assertIn('torch.zeros(8,64',module)
        self.assertIn('if not self.null_enabled:',module)
        for guard in ('padded_invariance=True','null_off_native_exact=True','real_only_attention_matches_native=True',
                      'projected_null_and_output_bias_zero=True'):
            self.assertIn(guard,worker)
        self.assertNotIn('torch',sys.modules)

    def parent_fixture(self,partial=False,guard_failure=False):
        with tempfile.TemporaryDirectory() as temporary:
            work=Path(temporary);out=work/'out';out.mkdir();source=work/'source';source.mkdir()
            mock=ModuleType('pilot_data');mock.CHECKPOINT_SHA=self.data.CHECKPOINT_SHA;mock.VERSION=self.data.VERSION
            mock.checkpoint_file=lambda root:Path(root)
            def prepare(cfg):
                (out/'environment.json').write_text(json.dumps(dict(java=str(work/'jre/bin/java'))))
            mock.prepare=prepare;calls=[]
            def run(args,timeout=1800,environment=None):
                args=list(map(str,args));calls.append(args)
                if 'preflight' in args:
                    if guard_failure:raise subprocess.CalledProcessError(1,args)
                    for arm in ('control','null'):
                        folder=out/arm;folder.mkdir()
                        (folder/'preflight.json').write_text(json.dumps(dict(passed=True,original_tensor_sha256='fixture-original')))
                if 'run' in args and any(a.endswith('run_pilot.py') for a in args):
                    for arm in ('control','null'):
                        (out/arm/'complete.json').write_text(json.dumps(dict(complete=not partial,updates=499 if partial else 500)))
            cfg=dict(output=str(out),worker_seconds=3600)
            values=dict(OUTPUT=out,SOURCE=source,CLI=work/'cli',DEPS=work/'deps',CHAIR=work/'chair',CONFIG=work/'config.json',
                 SOURCE_PAYLOADS={'fixture.txt':'fixture source, no model code'},
                 SOURCE_SHA256={'fixture.txt':hashlib.sha256(b'fixture source, no model code').hexdigest()},
                 SOURCE_VERSION=self.data.VERSION,CHECKPOINT_SHA=self.data.CHECKPOINT_SHA,CHECKPOINT_ROOT=str(work/'fixture.bin'),
                 PARENT_DEADLINE=time.monotonic()+7200,cfg=cfg,run=run,write_config=lambda:None,redact=lambda x:x,
                 hashlib=hashlib,json=json,os=os,sys=sys,Path=Path,time=time,zipfile=zipfile,traceback=traceback)
            with patch.dict(sys.modules,{'pilot_data':mock}),patch.dict(os.environ,{},clear=False):
                try:exec(compile((HERE/'notebook_run.py').read_text(encoding='utf-8'),'parent-fixture','exec'),values)
                except (ValueError,subprocess.CalledProcessError):pass
            status=json.loads((out/'run_status.json').read_text())
            self.assertTrue(out.with_name('out_review.zip').is_file())
            self.assertNotIn('torch',sys.modules)
            return calls,status

    def test_parent_mock_happy_path_and_stops_before_training_on_guard_failure(self):
        calls,status=self.parent_fixture()
        self.assertTrue(status['complete'])
        self.assertEqual(sum(any(a.endswith('score_pilot.py') for a in c) for c in calls),5)
        calls,status=self.parent_fixture(guard_failure=True)
        self.assertFalse(status['complete']);self.assertEqual(status['phase'],'preflight')
        self.assertFalse(any('run' in c and any(a.endswith('run_pilot.py') for a in c) for c in calls))

    def test_parent_mock_partial_arm_never_gets_ranked_or_retried(self):
        calls,status=self.parent_fixture(partial=True)
        self.assertFalse(status['complete'])
        self.assertFalse(any(any(a.endswith('score_pilot.py') for a in c) for c in calls))
        self.assertEqual(sum('run' in c and any(a.endswith('run_pilot.py') for a in c) for c in calls),1)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    receipt=dict(tests=result.testsRun,failures=len(result.failures),errors=len(result.errors),
                 passed=result.wasSuccessful(),scope='Host AST/syntax/hash, NumPy math and metadata mocks only',
                 Torch_models_CUDA_Kaggle_or_metric_scorers_executed=False)
    (HERE/'CHECKS.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
