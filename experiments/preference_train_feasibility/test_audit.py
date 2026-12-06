"""Small standard-library tests; no Torch/CUDA/Java/scorers or real dataset loads."""
import ast
from copy import deepcopy
import json
from pathlib import Path
import pickle
import sys
import tempfile
import unittest
from audit_common import (choose_ids,token_length,length_gap,pair_options,wilson,manual_outcome,
                          manual_sample,validate_beams,RULE)


def candidate(rank,text,flag,cider,length=10):
    return dict(image_id=8,beam_rank=rank,caption=text,flagged=flag,cider_raw=cider,length=length,
                supported_objects=['dog'] if not flag else [],flagged_objects=[dict(word='cat',object='cat')] if flag else [])


class Checks(unittest.TestCase):
    def test_sampling_order_independent(self):
        ids=list(range(100));a=choose_ids(ids,20)
        self.assertEqual(a,choose_ids(list(reversed(ids)),20));self.assertEqual(len(set(a)),20)
        with self.assertRaises(ValueError):choose_ids([1,1],1)

    def test_length_EOS_padding_and_cap(self):
        self.assertEqual(token_length([1,5,6,2,0]),(3,False))
        self.assertEqual(token_length([1]+[5]*20),(20,True))
        for path in ([1,5,0],[1,5,2,6],[1,1,2],[1]+[5]*21):
            with self.assertRaises(ValueError):token_length(path)

    def test_CIDEr_scale_threshold(self):
        a=candidate(0,'a dog',False,1.10);b=candidate(1,'a cat',True,1.)
        pairs,f=pair_options([a,b]);self.assertEqual(len(pairs),1)
        self.assertAlmostEqual(pairs[0]['delta_cider_x100'],10)
        a['cider_raw']=1.099;self.assertFalse(pair_options([a,b])[0])

    def test_length_filter_denominator(self):
        self.assertAlmostEqual(length_gap(7,10),.3)
        a=candidate(0,'a dog',False,2,7);b=candidate(1,'a cat',True,1,10)
        self.assertEqual(len(pair_options([a,b])[0]),1)
        a['length']=6;self.assertEqual(len(pair_options([a,b])[0]),0)

    def test_no_quality_only_pair_or_identical_pair(self):
        a=candidate(0,'a dog',False,2);b=candidate(1,'a cat',False,1)
        self.assertFalse(pair_options([a,b])[0])
        b.update(caption=' a   dog ',flagged=True);self.assertFalse(pair_options([a,b])[0])

    def test_empty_captions_not_counted_as_duplicates(self):
        rows=[candidate(0,'',False,0),candidate(1,'a dog',False,2),candidate(2,'a  dog',False,2)]
        _,f=pair_options(rows);self.assertEqual(f['empty'],1);self.assertEqual(f['duplicates'],1)

    def test_hard_rejected_tiebreak(self):
        a=candidate(0,'a dog',False,2);b=candidate(1,'a cat',True,1);c=candidate(2,'a cow',True,1.5)
        pairs,_=pair_options([b,a,c]);self.assertEqual(pairs[0]['rejected_rank'],2)

    def test_manual_denominator_includes_unclear(self):
        key={str(i):dict(chosen_side='A') for i in range(200)}
        labels=[dict(pair_id=str(i),choice='A' if i<160 else 'unclear') for i in range(200)]
        result=manual_outcome(labels,key);self.assertEqual(result['match_rate'],.8);self.assertFalse(result['manual_gate'])
        for i in range(160,180):labels[i]['choice']='A'
        for i in range(180,190):labels[i]['choice']='B'
        self.assertTrue(manual_outcome(labels,key)['manual_gate'])
        with self.assertRaises(ValueError):manual_outcome(labels[:-1],key)

    def test_manual_random_unique_images(self):
        records=[dict(image_id=i) for i in range(600)]
        self.assertEqual(manual_sample(records),manual_sample(list(reversed(records))))
        self.assertEqual(len(manual_sample(records)),200)

    def test_wilson(self):
        a,b=wilson(180,200);self.assertLess(a,.9);self.assertGreater(b,.9)
        self.assertIsNone(wilson(0,0))

    def test_beam_validation_rejects_partial_and_duplicate(self):
        beams=[dict(beam_rank=k,token_ids=[1,4,2],length=2,truncated=False,logprob_sum=-k-1.) for k in range(5)]
        row=dict(image_id=8,candidates=beams);validate_beams([row],[8])
        with self.assertRaises(ValueError):validate_beams([row,row],[8,9])
        damaged=deepcopy(row);damaged['candidates'][0]['length']=3
        with self.assertRaises(ValueError):validate_beams([damaged],[8])

    def test_runtime_scripts_parse_without_execution(self):
        here=Path(__file__).resolve().parent
        for name in ('audit_common.py','prepare_inputs.py','generate_candidates.py','score_candidates.py','manual_review.py'):
            ast.parse((here/name).read_text(encoding='utf-8'),filename=name)
        s=(here/'generate_candidates.py').read_text(encoding='utf-8')
        self.assertIn('torch.inference_mode()',s);self.assertIn('beam_search(model,memory,5,20)',s)
        for forbidden in ('torch.optim','loss.backward','model.train()'):self.assertNotIn(forbidden,s)
        source=(here/'score_candidates.py').read_text(encoding='utf-8')
        self.assertIn('training_documents',source);self.assertIn('113287',source)

    def test_chair_source_resolves_from_preserved_asset_directory(self):
        from score_candidates import load_chair
        oldpath=sys.path[:];oldmodule=sys.modules.pop('chair',None)
        try:
            with tempfile.TemporaryDirectory(prefix='chair-import-fixture-') as tmp:
                root=Path(tmp);(root/'chair.py').write_text('class CHAIR: pass\n',encoding='utf-8')
                (root/'chair.pkl').write_bytes(pickle.dumps({'fixture_only':True}))
                self.assertEqual(load_chair(root/'chair.pkl'),{'fixture_only':True})
        finally:
            sys.path[:]=oldpath;sys.modules.pop('chair',None)
            if oldmodule is not None:sys.modules['chair']=oldmodule


if __name__=='__main__':unittest.main(verbosity=2)
