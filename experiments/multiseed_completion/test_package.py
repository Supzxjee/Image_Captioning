"""Stdlib fixtures and source checks only; never execute notebook/model code."""
import copy,hashlib,json,tempfile,unittest
from pathlib import Path
from build import literals,source,P,E
from ce_binding import bind,sha

class Checks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)
        self.hashes={'runner.py':'sealed-source'};self.method='matched_visual_parallel3_xe10_v1'
        self.identity=dict(method=self.method,seed=43,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,sharing=False,sampler='image_grouped_43_plus_epoch',test_used=False,source=dict(sha256=self.hashes,commit='frozen'))
        self.history=[dict(epoch=i,CIDEr=1 if i in (8,9) else .5) for i in range(1,11)]
        self.write('identity.json',self.identity);self.write('source_receipt.json',self.identity['source'])
        self.write('progress.json',dict(updates=177110,epoch=11,phase='train',caption_events=5667470,best_epoch=8,best_CIDEr=1,history=self.history))
        for name in ('best.bin','checkpoint.bin'):(self.root/name).write_bytes(b'fixture metadata mock only')
        self.write('checkpoint_receipt.json',dict(updates=177110,sha256=sha(self.root/'checkpoint.bin')))
        self.write('best_receipt.json',dict(epoch=8,CIDEr=1,test_used=False,sha256=sha(self.root/'best.bin')))
    def write(self,name,obj):(self.root/name).write_text(json.dumps(obj),encoding='utf8')
    def test_best_not_fixed9_first_tie(self):
        b=bind(self.root,self.method,43,self.hashes,True);self.assertEqual(b['epoch'],8)
    def test_wrong_seed_method_sources(self):
        for method,seed,hashes in [(self.method,42,self.hashes),('bank_only_parallel3_xe10_v1',43,self.hashes),(self.method,43,{})]:
            with self.assertRaises(ValueError):bind(self.root,method,seed,hashes,True)
    def test_partial_ce_rejected_for_scst(self):
        p=json.loads((self.root/'progress.json').read_text());p['updates']=100;self.write('progress.json',p)
        self.write('checkpoint_receipt.json',dict(updates=100,sha256=sha(self.root/'checkpoint.bin')))
        self.assertEqual(bind(self.root,self.method,43,self.hashes,False)['updates'],100)
        with self.assertRaises(ValueError):bind(self.root,self.method,43,self.hashes,True)
    def test_corrupt_weights_and_wrong_best(self):
        (self.root/'best.bin').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):bind(self.root,self.method,43,self.hashes,True)
    def test_wrong_tie_selection(self):
        self.write('best_receipt.json',dict(epoch=9,CIDEr=1,test_used=False,sha256=sha(self.root/'best.bin')))
        with self.assertRaises(ValueError):bind(self.root,self.method,43,self.hashes,True)
    def test_resumed_output_nested_parent_not_ambiguous(self):
        nested=self.root/'input_source'/'previous';nested.mkdir(parents=True)
        (nested/'identity.json').write_text(json.dumps(self.identity))
        self.assertEqual(bind(self.root,self.method,43,self.hashes,True)['epoch'],8)
    def test_all_packaged_cells_and_hashes(self):
        manifest=json.loads((P/'BUILD.json').read_text());self.assertEqual(len(manifest),9)
        for name,entry in manifest.items():
            raw=(P/name).read_bytes();self.assertLess(len(raw),1000000);self.assertEqual(hashlib.sha256(raw).hexdigest(),entry['sha256'])
            nb=json.loads(raw);setup=literals(source(nb,1));payload=setup['SOURCE_PAYLOADS']
            for i,c in enumerate(nb['cells']):
                if c['cell_type']=='code':compile(''.join(c['source']),f'{name}:{i}','exec');self.assertFalse(c['outputs'])
            for n,s in payload.items():
                self.assertEqual(hashlib.sha256(s.encode()).hexdigest(),setup['SOURCE_SHA256'][n])
                if n.endswith('.py'):compile(s,n,'exec')
    def test_ce_only_guard_and_transport_changed(self):
        for kind,folder,file in [('BASELINE','matched_visual_baseline','BASELINE_MATCHED_PARALLEL3_XE10_2GPU.ipynb'),('M2','bank_only_ablation','M2_ONLY_BANK_ALIGNMENT_SEED42_XE10_2GPU.ipynb')]:
            original=literals(source(json.loads((E/folder/file).read_bytes()),1))['SOURCE_PAYLOADS']
            variants=[]
            for seed in (43,44):
                for tag in ('RUN1','RESUME'):
                    nb=json.loads((P/f'{kind}_CE_SEED{seed}_{tag}_2GPU.ipynb').read_bytes());values=literals(source(nb,1));p=values['SOURCE_PAYLOADS'];variants.append(p)
                    self.assertEqual(values['SEED'],seed)
                    self.assertEqual(set(p)-set(original),{'ce_binding.py'})
                    for name,s in original.items():
                        expected=s.replace("cfg.get('seed')!=42","cfg.get('seed') not in (42,43,44)") if name=='csa_full_runtime.py' else s
                        self.assertEqual(p[name],expected,name)
            self.assertTrue(all(x==variants[0] for x in variants))
    def test_scst_recipe_and_binding(self):
        nb=json.loads((P/'BASELINE_SEED43_BEAM_SCST2_VALID_TEST_2GPU.ipynb').read_bytes());v=literals(source(nb,1));p=v['SOURCE_PAYLOADS'];execution=source(nb,3)
        old=json.loads((E/'baseline_beam_scst/BASELINE_PARALLEL3_V188_BEAM_SCST_2EPOCH_VALID_TEST_2GPU.ipynb').read_bytes());orig=literals(source(old,1))['SOURCE_PAYLOADS']
        for name in ('beam_policy.py','speed_candidate.py','full_epoch_data.py','visual_only_model.py','run_csa_per_caption_test.py','baseline_scst_data.py'):self.assertEqual(p[name],orig[name])
        for text in ['seed=4342, XE_seed=43','learning_rate=4e-6','CE_weight=0','epochs=2','global_batch=32']:
            self.assertIn(text,p['run_baseline_scst.py'])
        self.assertNotIn('4242',p['run_baseline_scst.py']);self.assertIn("EXPECTED_CE_HASHES,True",execution);self.assertIn('matched_full_seed=True',execution)
        self.assertEqual(v['SOURCE_VERSION'],'');self.assertEqual(v['CHECKPOINT_SHA'],'')
        base=literals(source(json.loads((P/'BASELINE_CE_SEED43_RUN1_2GPU.ipynb').read_bytes()),1))
        self.assertEqual(v['EXPECTED_CE_HASHES'],base['SOURCE_SHA256'])
if __name__=='__main__':unittest.main(verbosity=2)
