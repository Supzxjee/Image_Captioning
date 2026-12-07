"""NumPy/stdlib fixtures only; never import a neural model/scorer."""
import ast,json,types,unittest
from pathlib import Path
from unittest.mock import patch
HERE=Path(__file__).resolve().parent

class Checks(unittest.TestCase):
    def test_grid_can_select_DO_instead_of_original(self):
        from weight_calibration_data import grid,fit,ORIGINAL
        data=[]
        for w in grid():
            score=2 if w==(0,.5) else 1 if w==ORIGINAL else .5
            m=dict(CIDEr=score,CHAIRs=.03,CHAIRi=.02,Recall=.5)
            data.append(dict(weights=list(w),arms={'CE43':dict(m),'SCST2_43':dict(m)}))
        self.assertEqual(fit(data)['weights'],[0,.5])
        self.assertEqual(len(grid()),66)

    def test_joint_guard_and_split(self):
        from weight_calibration_data import guards,split_ids
        b=dict(CIDEr=1,CHAIRs=.03,CHAIRi=.02,Recall=.5)
        baseline={'CE43':dict(b),'SCST2_43':dict(b)}
        proposal={'CE43':dict(b,CIDEr=2),'SCST2_43':dict(b,CIDEr=.9)}
        self.assertFalse(guards(proposal,baseline))
        x=split_ids(list(range(5000)));y=split_ids(list(reversed(range(5000))))
        self.assertEqual(x,y);self.assertEqual(len(x['TUNE']),2000)
        self.assertFalse(set(x['TUNE'])&set(x['CHECK']))

    def test_cohort_override_and_idempotence(self):
        shared=types.SimpleNamespace(DATA_SHA='same',lock=lambda:dict(expected_test_ids=[999],test_id_sha256='old'))
        ds=dict(images=[dict(cocoid=i,split='val') for i in range(5000)]+[dict(cocoid=10000,split='test')])
        ns=dict(shared=shared,json=json,sha=lambda p:'same',read=lambda p:ds)
        exec((HERE/'valid_override.py').read_text(encoding='utf-8'),ns)
        for _ in range(2):
            ns['configure_valid']({'dataset_json':'fixture'})
            self.assertEqual(shared.lock()['expected_test_ids'],list(range(5000)))
            self.assertEqual(len(shared.selected_test_rows(ds,shared.lock())),5000)

    def test_incomplete_or_overlap_rejected(self):
        shared=types.SimpleNamespace(DATA_SHA='same',lock=lambda:{})
        ds=dict(images=[dict(cocoid=i,split='val') for i in range(5000)]+[dict(cocoid=2,split='test')])
        ns=dict(shared=shared,json=json,sha=lambda p:'same',read=lambda p:ds)
        exec((HERE/'valid_override.py').read_text(encoding='utf-8'),ns)
        with self.assertRaises(ValueError):ns['configure_valid']({'dataset_json':'fixture'})

    def test_source_contracts_still_strict(self):
        import gzip
        x=json.loads(gzip.decompress((HERE/'capture_sources.json.gz').read_bytes()))
        for stage,files in x.items():
            for name,s in files.items():
                if name.endswith('.py'):ast.parse(s)
            d=files['csa_per_caption_test_data.py'];self.assertIn('def validate_checkpoint_state',d)
            self.assertIn('module.configure_valid(cfg)',files['run_csa_per_caption_test.py'])
            self.assertIn("r['split'] == 'val'",files['csa_per_caption_rerank_data.py'])
            self.assertNotIn('311ff29fc3dab1dde650a01b141c2498fbc44a4d7f96f63059dfffe0bdd6e776',files['csa_per_caption_rerank_data.py'])
            self.assertIn("['reference_sha256']",files['csa_per_caption_rerank_data.py'])
        self.assertIn('a51e7ec2',x['CE43']['csa_per_caption_test_data.py'])
        self.assertIn('validate_eval_binding',x['SCST2_43']['csa_per_caption_test_data.py'])

if __name__=='__main__':unittest.main(verbosity=2)
