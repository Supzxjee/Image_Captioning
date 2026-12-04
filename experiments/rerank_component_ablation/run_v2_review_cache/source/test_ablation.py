"""Standard library/mock tests only; no Torch, metric package or Java."""
import copy
import unittest
import sys
from ablation_data import select,validate,CHECKPOINT,VERSION,METRICS
from captioning.multiscore_reranking import rerank_multiscore

def row():
    return dict(coco_id=1,candidates=[dict(caption='a dog',logprob=v) for v in [0,-1,-2,-3,-4]],clipscore=[0,.9,1,0,0],detected={'dog':.9},expected_D='a dog',expected_DCO='a dog',expected_DCO_rank=1)

class Checks(unittest.TestCase):
    def test_zero_weight_shortcut_matches_original(self):
        r=row()
        for i,c in enumerate(r['candidates']):c['caption']='a cat' if i%2 else 'two dogs'
        record=dict(candidates=[dict(c,clipscore=s) for c,s in zip(r['candidates'],r['clipscore'])])
        for policy,cw in [('D',0.),('DC',4/7)]:
            original,_=rerank_multiscore(record,r['detected'],cw,0.)
            self.assertEqual(select(r,policy),(original['original_rank'],original['caption']))
    def test_dc_retains_original_weight_ratio(self):
        r=row();r['clipscore']=[.5,0,1,0,0]
        # D=.3,C=.4 chooses rank2; transferring omitted O to D would choose rank0.
        self.assertEqual(select(r,'DC')[0],2)
    def test_decoder_uses_raw_probability_and_stable_ties(self):
        r=row();r['candidates'][0]['caption']='a very long caption about a dog';r['candidates'][0]['logprob']=1
        self.assertEqual(select(r,'D')[0],0)
        for c in r['candidates']:c['logprob']=0
        self.assertEqual(select(r,'D')[0],0)
    def test_constant_scores_use_earlier_beam(self):
        r=row();r['clipscore']=[.5]*5
        for c in r['candidates']:c['logprob']=0
        self.assertEqual(select(r,'DCO')[0],0)
    def test_invalid_inputs_rejected(self):
        for change in ('clip_nan','logprob_nan','short','wrongpolicy','detection_nan'):
            r=row()
            if change=='clip_nan':r['clipscore'][0]=float('nan')
            elif change=='logprob_nan':r['candidates'][0]['logprob']=float('nan')
            elif change=='short':r['candidates'].pop()
            elif change=='detection_nan':r['detected']['dog']=float('nan')
            with self.assertRaises(ValueError):select(r,'wrong' if change=='wrongpolicy' else 'DC')
    def test_reference_blindness_and_object_drop(self):
        a=row();b=copy.deepcopy(a);b['references']=['a cat']*5;b['detected']={'cat':1}
        self.assertEqual(select(a,'DC'),select(b,'DC'))
    def test_exact_source_and_caption_validation(self):
        r=row();r['expected_DCO_rank']=select(r,'DCO')[0]
        s=dict(source_version=VERSION,checkpoint_sha256=CHECKPOINT,seed=43,SCST_epochs=2,rows=[r],references=[dict(coco_id=1,references=['a dog']*5)],historical_metrics={p:{k:.1 for k in METRICS} for p in ('D','DCO')})
        self.assertTrue(validate(s,images=1))
        for corruption in ('checkpoint','duplicate','reference_ids','caption'):
            x=copy.deepcopy(s)
            if corruption=='checkpoint':x['checkpoint_sha256']='wrong'
            elif corruption=='duplicate':x['rows'].append(x['rows'][0])
            elif corruption=='reference_ids':x['references'][0]['coco_id']=2
            else:x['rows'][0]['expected_D']='wrong'
            with self.assertRaises(ValueError):validate(x,images=1)
    def test_no_neural_or_scorer_import(self):
        self.assertNotIn('torch',sys.modules);self.assertNotIn('pycocoevalcap',sys.modules)

if __name__=='__main__':unittest.main(verbosity=2)
