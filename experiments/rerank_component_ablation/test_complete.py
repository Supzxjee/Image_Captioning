import unittest
from complete_selection import choose,WEIGHTS

class Checks(unittest.TestCase):
    def test_all_policies_and_ratios(self):
        self.assertEqual(set(WEIGHTS),{'D','C','O','DC','DO','CO','DCO'})
        for w in WEIGHTS.values():self.assertAlmostEqual(sum(w),1)
        self.assertEqual(WEIGHTS['DO'],(.5,0,.5))
        self.assertEqual(WEIGHTS['CO'],(0,4/7,3/7))

    def test_component_and_pair_choices(self):
        r={'features':[[1,0,0],[0,1,0],[0,0,1],[.7,.7,.7],[0,0,0]]}
        self.assertEqual([choose(r,p) for p in ('D','C','O')],[0,1,2])
        for p in ('DC','DO','CO','DCO'):self.assertEqual(choose(r,p),3)

    def test_ties_and_input_validation(self):
        self.assertEqual(choose({'features':[[1,1,1]]*5},'DCO'),0)
        with self.assertRaises(ValueError):choose({'features':[[float('nan'),0,0]]*5},'D')
        with self.assertRaises(ValueError):choose({'features':[[0,0,0]]*4},'C')

    def test_no_reference_dependency(self):
        r={'features':[[1,0,0],[0,1,0],[0,0,1],[0,0,0],[0,0,0]],'references':['bad']}
        a=choose(r,'C');r['references']=['different'];self.assertEqual(a,choose(r,'C'))

if __name__=='__main__':unittest.main(verbosity=2)
