"""Host metadata/AST/mock checks only. Never import real Torch or run scorers."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

from make_notebook import NAME, HERE, ROOT, literals


def selected_function(source, name, scope):
    tree=ast.parse(source)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),name,'exec'),scope)
    return scope[name]


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=HERE/NAME
        cls.nb=json.loads(cls.path.read_text(encoding='utf-8'))
        cls.config=''.join(cls.nb['cells'][1]['source'])
        cls.runner=''.join(cls.nb['cells'][3]['source'])
        cls.values=literals(cls.config)
        cls.payload=cls.values['SOURCE_PAYLOADS']

    def test_compile_seals_clean_notebook_and_local_import_closure(self):
        for i,c in enumerate(self.nb['cells']):
            if c['cell_type']=='code':
                compile(''.join(c['source']),f'cell{i}','exec')
                self.assertEqual(c['outputs'],[])
                self.assertIsNone(c['execution_count'])
        allowed={'argparse','ast','collections','contextlib','copy','datetime','gzip','hashlib','h5py',
            'importlib','io','itertools','json','math','nltk','numpy','os','pathlib','pattern',
            'pickle','pycocoevalcap','random','re','requests','shutil','subprocess','sys','tarfile',
            'tempfile','time','torch','types','typing','unittest','urllib','zipfile'}
        for name,code in self.payload.items():
            self.assertEqual(hashlib.sha256(code.encode()).hexdigest(),self.values['SOURCE_SHA256'][name])
            if not name.endswith('.py'):continue
            tree=ast.parse(code,filename=name)
            compile(code,name,'exec')
            for n in ast.walk(tree):
                imports=[v.name.split('.')[0] for v in n.names] if isinstance(n,ast.Import) else [n.module.split('.')[0]] if isinstance(n,ast.ImportFrom) and n.module and not n.level else []
                for module in imports:
                    self.assertTrue(module in sys.stdlib_module_names or module in allowed or module+'.py' in self.payload or module+'/__init__.py' in self.payload,(name,module))
        manifest=json.loads((HERE/'SOURCE_MANIFEST.json').read_text())
        self.assertEqual(manifest['notebook_sha256'],hashlib.sha256(self.path.read_bytes()).hexdigest())
        self.assertEqual(manifest['source_sha256'],self.values['SOURCE_SHA256'])

    def test_source_architecture_and_scst_recipe_preserved(self):
        self.assertEqual(self.values['SOURCE_VERSION'],'ducanh3/notebook7bc83c4c76/188')
        self.assertEqual(self.values['CHECKPOINT_SHA'],'1eade1fca3b872091b2f2a345a04d8141a887d3fcd1e5772e4952a495c5f4e6b')
        self.assertEqual(self.values['WALL_HOURS'],10)
        self.assertEqual(self.values['CHECKPOINT_ROOT'],'')
        self.assertEqual(self.values['RESUME_ROOT'],'')
        parent=json.loads((ROOT/'experiments/beam_scst_epoch1/BEAM_SCST_FULL_EPOCH1_SEED43_V179_V2_2GPU.ipynb').read_text(encoding='utf-8'))
        old=literals(''.join(parent['cells'][1]['source']))['SOURCE_PAYLOADS']
        for name in ('captioning/scst.py','beam_policy.py','scst_cache.py','scst_dataset_mount.py','CACHE_PARTS.json'):
            self.assertEqual(self.payload[name],old[name])
        self.assertEqual(self.payload['speed_candidate.py'],(ROOT/'experiments/beam_scst_epoch1/speed_candidate.py').read_text(encoding='utf-8'))
        source=self.payload['run_baseline_scst.py']
        for text in ('epoch <= 2','epoch*STEPS','epochs=2','IMAGES, GLOBAL_BATCH, STEPS = 113287, 32, 3541',
            'learning_rate=4e-6','CE_weight=0','seed=4242, XE_seed=42','29553424',
            "('core.project', 'core.embedding', 'core.decoder', 'core.head')"):
            self.assertIn(text,source)
        for name in ('update',):
            # Nested update changes only batching/gradient-group checks, not reward or loss.
            before=next(n for n in ast.walk(ast.parse(old['run_beam_epoch.py'])) if isinstance(n,ast.FunctionDef) and n.name==name)
            after=next(n for n in ast.walk(ast.parse(source)) if isinstance(n,ast.FunctionDef) and n.name==name)
            normalized=ast.unparse(after).replace('batch_rows(data, rows, device)','data.batch(rows, device)').replace("('core.project', 'core.embedding', 'core.decoder', 'core.head')","('core', 'object_prompt', 'relation_prompt')")
            self.assertEqual(normalized,ast.unparse(before))
        self.assertNotIn('CSAPatchCaptioner(',source)
        self.assertIn('VisualOnlyContext as SemanticContext',self.payload['full_epoch_data.py'])

    def test_resume_boundaries_two_epochs_and_rejections(self):
        scope={};exec(self.payload['contracts.py'],scope)
        identity={'method':'fixture'}
        for epoch in (1,2):
            for step in range(3542):
                cursor=min(step*32,113287)
                receipt=dict(identity=identity,source_sha256=scope['SOURCE_SHA'],epoch=epoch,
                    cursor_images=cursor,updates=(epoch-1)*3541+step)
                self.assertEqual(scope['validate_resume'](receipt,identity),(epoch,cursor,receipt['updates']))
        receipt=dict(identity=identity,source_sha256=scope['SOURCE_SHA'],epoch=2,cursor_images=0,updates=3541)
        for changes in ({'epoch':0},{'epoch':3},{'cursor_images':7},{'updates':0},{'source_sha256':'foreign'},
                        {'identity':{}},{'epoch':True},{'cursor_images':113288}):
            with self.assertRaises(ValueError):scope['validate_resume'](dict(receipt,**changes),identity)
        self.assertEqual(scope['next_position'](1,113287,3541),(2,0,3541))

    def test_metadata_guard_accepts_exact_baseline_rejects_foreign(self):
        sealed=json.loads(self.payload['BASELINE_TRAINING_LOCK.json'])
        scope=dict(read=lambda p:sealed,HERE=HERE,lock=lambda:{'training_commit':'5eb012279e6fd0b5e47a56710ed5e3efa7449d2f'},METHOD='matched_visual_parallel3_xe10_v1')
        validate=selected_function(self.payload['baseline_test_data.py'],'validate_checkpoint_state',scope)
        model={'core.project.fixture'+str(i):None for i in range(76)}
        model['core.embedding.weight']=SimpleNamespace(shape=(10000,512))
        ck=dict(state=dict(epoch=10,batch_cursor=0,phase='train',updates=159399,caption_events=5100723,
            best_epoch=9,history=[dict(epoch=e) for e in range(1,10)],best_CIDEr=sealed['best_VALID_CIDEr']),
            identity=dict(method=scope['METHOD'],seed=42,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,
                semantic_conditioning=False,sharing=False,sampler='image_grouped_42_plus_epoch',
                source=dict(sha256=sealed['source_sha256'],commit=scope['lock']()['training_commit'])),model=model)
        validate(ck)
        for changes in ({'seed':43},{'decoder_layers':4},{'semantic_conditioning':True}):
            bad=copy.deepcopy(ck);bad['identity'].update(changes)
            with self.assertRaises(ValueError):validate(bad)
        bad=copy.deepcopy(ck);bad['model']['core.nouns']=None
        with self.assertRaises(ValueError):validate(bad)

    def test_endpoint_loader_mock_and_hash_rejection(self):
        cfg=dict(output='out',endpoint_root='endpoint',eval_update=7082,scst_epoch=2,source_hashes={'fixture':'sha'})
        sha=self.values['CHECKPOINT_SHA']
        receipt=dict(updates=7082,epoch=2,source_sha256=sha,sha256='fixturehash',
            identity=dict(method='baseline_parallel3_beam_scst_two_epochs_v1',source_hashes=cfg['source_hashes']))
        ck=dict(model={},updates=7082,epoch=2,source_sha256=sha)
        d=SimpleNamespace(CHECKPOINT_SHA=sha,runtime_policy=lambda a,b:(a,b))
        scope=dict(Path=Path,read=lambda p:{'torch_version':'fixture'} if p.name=='training_runtime.json' else receipt,
            sha=lambda p:'fixturehash',contracts=lambda c:d)
        fake=ModuleType('torch');fake.__version__='fixture';fake.load=lambda *a,**kw:ck
        fn=selected_function(self.payload['run_csa_per_caption_test.py'],'checked_weights',scope)
        with patch.dict(sys.modules,{'torch':fake}):
            self.assertEqual(fn(cfg),(ck,('fixture','fixture')))
            with self.assertRaises(ValueError):fn(dict(cfg,scst_epoch=1))
            scope['sha']=lambda p:'damaged'
            with self.assertRaises(ValueError):fn(cfg)

    def test_valid_cache_rebinding_and_split_switch_mock(self):
        dataset={'images':[dict(cocoid=i,split='val') for i in range(5000)]+
                          [dict(cocoid=i,split='test') for i in range(5000,10000)]}
        original=dict(source_version=self.values['SOURCE_VERSION'],checkpoint_sha256=self.values['CHECKPOINT_SHA'],
            epoch=9,updates=159399,method='matched',seed=42,expected_test_ids=list(range(5000,10000)),
            beam_width=5,max_new_tokens=20,length_normalization=False,reranking=False)
        saved={};current={}
        def read(path):
            name=Path(path).name
            if name=='dataset.json':return dataset
            if name in saved:return copy.deepcopy(saved[name])
            if name=='SMOKE_SOURCE.json':return {'vocabulary_sha256':'vocab'}
            if name=='test_lock.json':return copy.deepcopy(current['old'])
            if name=='stage_receipt.json':return {'method':'old','stage_files_sha256':{'patches.npy':'unchanged'}}
            raise AssertionError(name)
        sha=lambda path:'dataset' if Path(path).name=='dataset.json' else 'vocab' if Path(path).name=='vocabulary.json' else 'receipt'
        scope=dict(Path=Path,hashlib=hashlib,json=json,read=read,sha=sha,
            save=lambda path,value:saved.update({Path(path).name:copy.deepcopy(value)}),
            shared=SimpleNamespace(DATA_SHA='dataset'),baseline=SimpleNamespace(lock=lambda:copy.deepcopy(original),METHOD='matched'),
            SOURCE_SHA=self.values['CHECKPOINT_SHA'],_cfg=None,__file__=str(HERE/'baseline_scst_data.py'))
        for name in ('configure_valid','lock','validate_lock','bind_valid'):
            selected_function(self.payload['baseline_scst_data.py'],name,scope)
        cfg=dict(dataset_json='dataset.json',output='out',checkpoint_root='best.bin',split='val')
        scope['configure_valid'](cfg)
        expected=scope['lock']();self.assertEqual(expected['expected_test_ids'],list(range(5000)))
        current['old']=dict(expected,checkpoint_sha256='b0c5bde0921a4c828ac094b264f502654224aa9365ee40cdce1c15c82fe9aeef')
        scope['bind_valid'](cfg)
        self.assertEqual(saved['stage_receipt.json']['stage_files_sha256'],{'patches.npy':'unchanged'})
        self.assertEqual(saved['test_lock.json']['checkpoint_sha256'],self.values['CHECKPOINT_SHA'])
        scope['validate_lock'](saved['test_lock.json'])
        scope['configure_valid'](dict(cfg,split='test'))
        self.assertEqual(scope['lock']()['expected_test_ids'],list(range(5000,10000)))
        with self.assertRaises(ValueError):scope['validate_lock'](saved['test_lock.json'])

    def test_orchestration_test_is_fixed_and_resume_preserves_exports(self):
        self.assertLess(self.runner.index('weights=checkpoint('),self.runner.index("SOURCE/'cuda_runtime_guard.py'"))
        self.assertLess(self.runner.index('bind_valid(cfg)'),self.runner.index("phase='preflight'"))
        self.assertIn('for epoch in (1,2):',self.runner)
        self.assertIn("endpoint_root=str(OUTPUT/'epoch2')",self.runner)
        self.assertIn('eval_update=7082',self.runner)
        self.assertIn('matched_full_seed=False',self.runner)
        self.assertIn("('meteor',600),('spice',1800),('chair',600),('combine',120)",self.runner)
        self.assertNotIn('reranker',self.runner)
        self.assertIn("for name in ('pilot_checkpoint.bin','pilot_checkpoint_receipt.json'):shutil.copyfile(src/name,dst/name)",self.runner)
        self.assertIn("('vocabulary.json','test_references.json')",self.payload['test199_data.py'])
        self.assertIn("cfg.get('cached_reference_ptb') else tok.tokenize",self.payload['run_csa_per_caption_test.py'])
        self.assertIn("beams_rank{rank}.json",self.payload['run_csa_per_caption_test.py'])


if __name__=='__main__':unittest.main(verbosity=2)
