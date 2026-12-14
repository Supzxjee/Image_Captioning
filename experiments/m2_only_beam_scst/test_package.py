"""Static and mocked metadata checks only: never import Torch or run a scorer."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

P = Path(__file__).resolve().parent
M = P.parent/'multiseed_completion'
NB = P/'M2_ONLY_V232_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb'
notebook = json.loads(NB.read_bytes())
setup = ''.join(notebook['cells'][1]['source'])
tree = ast.parse(setup)


def literal(name):
    return ast.literal_eval(next(n.value for n in tree.body if isinstance(n, ast.Assign)
        and isinstance(n.targets[0], ast.Name) and n.targets[0].id == name))


payload = literal('SOURCE_PAYLOADS')
manifest = json.loads((P/'BUILD.json').read_bytes())
base = M/'baseline43_scst_run3_cache'
ce = M/'m2_43_resume1_cache'


def read(path):
    return json.loads(Path(path).read_bytes())


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def function(source, name):
    return next(n for n in ast.walk(ast.parse(source)) if isinstance(n, ast.FunctionDef) and n.name == name)


class Checks(unittest.TestCase):
    def test_packaging(self):
        self.assertLess(NB.stat().st_size, 1_000_000)
        self.assertEqual(sha(NB), manifest['sha256'])
        for i,c in enumerate(notebook['cells']):
            self.assertEqual(c['source'], ''.join(c['source']).splitlines(keepends=True))
            if c['cell_type'] == 'code':
                self.assertEqual(c['outputs'], [])
                for sep in ('', '\n'):
                    compile(sep.join(c['source']), f'cell{i}', 'exec')
        for n,s in payload.items():
            self.assertEqual(hashlib.sha256(s.encode()).hexdigest(), manifest['payload_sha256'][n], n)
            if n.endswith('.py'):
                compile(s,n,'exec')
        self.assertEqual(literal('SOURCE_VERSION'), 'ducanh3/notebook7bc83c4c76/232')
        self.assertEqual(literal('WALL_HOURS'), 10)
        self.assertNotIn('visual_only_model.py', payload)
        self.assertEqual((Path('C:/Users/leduc/Downloads')/NB.name).read_bytes(), NB.read_bytes())

    def test_original_baseline_recipe(self):
        ident = read(base/'identity_rank0.json')
        for n in ['beam_policy.py','speed_candidate.py','captioning/scst.py','patch_beam.py']:
            self.assertEqual(hashlib.sha256(payload[n].encode()).hexdigest(), ident['source_hashes'][n], n)
        original = (base/'source/run_baseline_scst.py').read_text(encoding='utf8')
        candidate = payload['run_m2_scst.py']
        # Ignore only the expanded diagnostic gradient groups, not training operations.
        def update_ast(s):
            f=copy.deepcopy(function(s,'update'))
            f.body=[n for n in f.body if not (isinstance(n,ast.If) and isinstance(n.test,ast.Name) and n.test.id=='guard_gradients')]
            return ast.dump(f,include_attributes=False)
        self.assertEqual(update_ast(original), update_ast(candidate))
        for name in ['optimizer','IMAGES']:
            def assignments(s):
                return [ast.dump(n.value,include_attributes=False) for n in ast.walk(ast.parse(s))
                        if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in n.targets)]
            self.assertEqual(assignments(original),assignments(candidate))
        for term in ['torch.manual_seed(4342+rank)','np.random.seed(4342+rank)',
                     'torch.cuda.manual_seed_all(4342+rank)','learning_rate=4e-6',
                     "betas=[.9, .99]",'gradient_clipping=False',"precision='FP32'",'epochs=2',
                     'accumulation=4','local_microbatch=4','denominator=20',
                     "order='original sealed cache, once, no shuffle/replacement'",'while epoch <= 2',
                     "optimizer.load_state_dict(prior['optimizer'])",'np.random.set_state']:
            self.assertIn(term,candidate)
        self.assertEqual(manifest['baseline_recipe']['seed'],4342)
        self.assertEqual(manifest['baseline_recipe']['XE_seed'],43)
        self.assertIn("method='m2_only_parallel3_beam_scst_two_epochs_v1'",candidate)
        self.assertIn('49239288',candidate)
        self.assertNotIn('VisualOnlyCaptioner',candidate)

    def test_retained_ce_architecture(self):
        sources=read(ce/'source_receipt.json')['sha256']
        self.assertEqual(literal('EXPECTED_CE_HASHES'),sources)
        for n in ['bank_only_model.py','csa_patch_model.py','bank_layers.py','memory_fusion.py']:
            self.assertEqual(hashlib.sha256(payload[n].encode()).hexdigest(),sources[n])
        self.assertIn('from bank_only_model import BankOnlyContext',payload['full_epoch_data.py'])
        model=payload['bank_only_model.py']
        self.assertIn('del self.object_prompt',model)
        self.assertIn('del self.relation_prompt',model)
        self.assertIn('return self.core.encode(patches, valid)',model)
        eval_code=payload['run_csa_per_caption_test.py']
        self.assertIn('BankOnlyCaptioner(len(words)',eval_code)
        self.assertIn('M2_ONLY_BEAM_SCST_TEST5000_COMPLETE',eval_code)
        self.assertIn("beams_rank{rank}.json",eval_code)

    def test_source_and_checkpoint_binding(self):
        ns={}
        exec(compile(payload['ce_binding.py'],'metadata_binding','exec'),ns)
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            for n in ['identity.json','progress.json','source_receipt.json','best_receipt.json','checkpoint_receipt.json']:
                d=read(ce/n)
                if n=='best_receipt.json':d['sha256']=hashlib.sha256(b'fakebest').hexdigest()
                if n=='checkpoint_receipt.json':d['sha256']=hashlib.sha256(b'fakelatest').hexdigest()
                (root/n).write_text(json.dumps(d),encoding='utf8')
            (root/'best.bin').write_bytes(b'fakebest');(root/'checkpoint.bin').write_bytes(b'fakelatest')
            args=(root,'bank_only_parallel3_xe10_v1',43,literal('EXPECTED_CE_HASHES'),True)
            result=ns['bind'](*args)
            self.assertEqual(result['epoch'],8)
            self.assertEqual(result['CIDEr'],1.2071377467630826)
            for index,value in [(1,'matched_visual_parallel3_xe10_v1'),(2,42),(3,{})]:
                bad=list(args);bad[index]=value
                with self.assertRaises(ValueError):ns['bind'](*bad)
            (root/'best.bin').write_bytes(b'bad')
            with self.assertRaises(ValueError):ns['bind'](*args)

    def test_m2_checkpoint_metadata(self):
        binding=dict(identity=read(ce/'identity.json'),history=read(ce/'progress.json')['history'],
                     epoch=8,CIDEr=1.2071377467630826,sha256=manifest['CE_checkpoint_sha256'],
                     version='ducanh3/notebook7bc83c4c76/232')
        class Shape:
            def __init__(self,shape):self.shape=shape
        names={}
        for prefix in ['project','noun_agg','verb_agg','object1','object2','relation','embedding','decoder','head']:
            names['core.'+prefix+'.weight']=Shape((1,))
        names.update({'core.nouns':Shape((5269,512)),'core.verbs':Shape((1594,512)),
                      'core.embedding.weight':Shape((10000,512))})
        while len(names)<166:names['core.decoder.mock'+str(len(names))]=Shape((1,))
        state=dict(epoch=9,batch_cursor=0,phase='train',updates=141688,caption_events=4533976,
                   best_epoch=8,history=binding['history'][:8],best_CIDEr=binding['CIDEr'])
        ck=dict(state=state,identity=binding['identity'],model=names)
        common=types.ModuleType('real_bank_data');common.read=read;common.sha=sha;common.save=lambda *args:None
        shared=types.ModuleType('test199_data')
        shared.lock=lambda:dict(expected_test_ids=list(range(5000)),test_id_sha256='fixture',
                               beam_width=5,max_new_tokens=20,length_normalization=False,reranking=False)
        with tempfile.TemporaryDirectory() as tmp,patch.dict(sys.modules,{'real_bank_data':common,'test199_data':shared}):
            target=Path(tmp)/'m2_test_data.py';(target.parent/'CE_BINDING.json').write_text(json.dumps(binding))
            ns={'__file__':str(target)}
            exec(compile(payload['m2_test_data.py'],'m2_metadata','exec'),ns)
            self.assertEqual(ns['validate_checkpoint_state'](ck)['method'],'bank_only_parallel3_xe10_v1')
            for mode in ['M3','baseline','wrong_bank','wrong_state']:
                bad=copy.deepcopy(ck)
                if mode=='M3':bad['model']['object_prompt.weight']=Shape((1,))
                if mode=='baseline':del bad['model']['core.noun_agg.weight']
                if mode=='wrong_bank':bad['model']['core.nouns']=Shape((1,512))
                if mode=='wrong_state':bad['state']['updates']+=1
                with self.assertRaises(ValueError):ns['validate_checkpoint_state'](bad)
            self.assertEqual(ns['runtime_policy']('2.11.0+cu130','2.11.0+cu130')['cuda_wheel_changed'],False)
            with self.assertRaises(RuntimeError):ns['runtime_policy']('2.11.0+cpu','2.11.0+cpu')

    def test_resume_positions_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            target=Path(tmp)/'contracts.py';(target.parent/'CE_BINDING.json').write_text(json.dumps({'sha256':'fixture'}))
            ns={'__file__':str(target)};exec(compile(payload['contracts.py'],'resume_metadata','exec'),ns)
            identity={'method':'M2fixture'}
            for e,c,u in [(1,0,0),(1,32,1),(1,113287,3541),(2,0,3541),(2,113287,7082)]:
                receipt=dict(identity=identity,source_sha256='fixture',epoch=e,cursor_images=c,updates=u)
                self.assertEqual(ns['validate_resume'](receipt,identity),(e,c,u))
                bad=dict(receipt,updates=u+1)
                with self.assertRaises(ValueError):ns['validate_resume'](bad,identity)
            with self.assertRaises(ValueError):ns['validate_resume'](receipt,{'method':'Full'})
        body=''.join(notebook['cells'][3]['source'])
        self.assertIn("binding['sha256']!='"+manifest['CE_checkpoint_sha256']+"'",body)
        self.assertIn("binding['epoch']!=8",body)
        self.assertIn("for epoch in (1,2):",body)
        self.assertIn("endpoint_root=str(OUTPUT/'epoch2')",body)
        self.assertIn('reranking=False',body)
        self.assertIn("cfg['train_seconds']=PARENT_DEADLINE-time.monotonic()-7200",body)
        self.assertIn("from m2_scst_data import prepare_test",body)
        self.assertLess(body.index("policy=runtime_policy(ce_runtime,now_runtime)"),body.index("phase='training'"))
        self.assertNotIn('run_baseline_scst.py',body)


if __name__=='__main__':
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(Checks)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    receipt=dict(status='PASS' if result.wasSuccessful() else 'FAIL',test_cases=result.testsRun,
        failures=len(result.failures),errors=len(result.errors),notebook_sha256=sha(NB),
        scope='Static + stdlib mocked metadata; no Torch/CUDA/model/scorer/Kaggle run',
        model_execution=False)
    (P/'CHECKS.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf8')
    sys.exit(0 if result.wasSuccessful() else 1)
