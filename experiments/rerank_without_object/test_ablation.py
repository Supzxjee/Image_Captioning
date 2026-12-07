"""Stdlib-only author/Kaggle input checks; no model or metric execution."""
import copy
import sys
import unittest
from ablation_data import select, validate, CHECKPOINT, VERSION, METRICS


def row():
    return dict(coco_id=1, candidates=[dict(caption='a dog ' + str(i), logprob=-i) for i in range(5)],
                clipscore=[0, .9, 1, 0, 0], expected_D='a dog 0')


class Checks(unittest.TestCase):
    def test_locked_weight_ratio(self):
        r = row(); r['clipscore'] = [.5, 0, 1, 0, 0]
        self.assertEqual(select(r, 'DC')[0], 2)
        self.assertEqual(select(r, 'D')[0], 0)

    def test_constant_stable_tie(self):
        r = row(); r['clipscore'] = [.5] * 5
        for c in r['candidates']: c['logprob'] = 0
        self.assertEqual(select(r, 'DC')[0], 0)

    def test_reject_detector_and_reference_fields(self):
        for name in ('detected', 'references', 'GT', 'object_score', 'roi'):
            r = row(); r[name] = {'forbidden': 1}
            with self.assertRaises(ValueError): select(r, 'DC')

    def test_invalid_scores_and_beams(self):
        for mode in ('clip', 'logprob', 'short', 'extra', 'policy'):
            r = row()
            if mode == 'clip': r['clipscore'][0] = float('nan')
            elif mode == 'logprob': r['candidates'][0]['logprob'] = float('inf')
            elif mode == 'short': r['candidates'].pop()
            elif mode == 'extra': r['candidates'][0]['average_logprob'] = 1
            with self.assertRaises(ValueError): select(r, 'DCO' if mode == 'policy' else 'DC')

    def test_no_length_normalization(self):
        r = row(); r['candidates'][0]['caption'] = 'a dog sitting on a chair in a room near a window'
        self.assertEqual(select(r, 'D')[0], 0)

    def test_source_scope_and_replay(self):
        s = dict(source_version=VERSION, checkpoint_sha256=CHECKPOINT, seed=43, SCST_epochs=0,
                 rows=[row()], references=[dict(coco_id=1, references=['a dog'] * 5)],
                 historical_metrics={'D': {k: .1 for k in METRICS}})
        self.assertTrue(validate(s, images=1))
        for mode in ('source', 'stage', 'duplicate', 'reference', 'caption'):
            a = copy.deepcopy(s)
            if mode == 'source': a['checkpoint_sha256'] = 'wrong'
            elif mode == 'stage': a['SCST_epochs'] = 2
            elif mode == 'duplicate': a['rows'].append(row())
            elif mode == 'reference': a['references'][0]['coco_id'] = 2
            else: a['rows'][0]['expected_D'] = 'wrong'
            with self.assertRaises(ValueError): validate(a, images=1)

    def test_no_forbidden_imports(self):
        self.assertFalse(any(n in sys.modules for n in ('torch', 'ultralytics', 'pycocoevalcap')))


if __name__ == '__main__': unittest.main(verbosity=2)
