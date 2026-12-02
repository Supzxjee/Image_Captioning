import unittest
import numpy as np
from cache_header_probe import inspect, plain, MODEL

class Dataset:
    def __init__(self, values):
        self.values = np.asarray(values)
        self.shape, self.dtype = self.values.shape, self.values.dtype
        self.attrs, self.chunks, self.compression, self.reads = {}, None, None, 0
    def __getitem__(self, index):
        self.reads += 1
        return self.values[index]

class File(dict):
    def __init__(self, model=None, width=768):
        super().__init__(features=Dataset(np.ones((5,50,width),np.float16)),
                         imgids=Dataset(np.array([10,20,30,40,50],np.int64)))
        self.attrs = {} if model is None else {'model_id': model}
    def visititems(self, callback):
        for name,obj in self.items(): callback(name,obj)

class Checks(unittest.TestCase):
    def test_missing_and_wrong_model_are_reported_without_inference(self):
        for model in (None, 'openai/clip-vit-base-patch16'):
            r=inspect(File(model))
            self.assertFalse(r['root_model_id_matches_required'])
            self.assertFalse(r['encoder_identity_verified'])
            self.assertEqual(r['root_model_id_actual'],model)
    def test_bounded_samples_exact_ids_and_no_model_execution(self):
        f=File(MODEL.encode())
        phases=[]
        def progress(message):
            if message.startswith('Reading imgids'):
                self.assertEqual(f['imgids'].reads,0)
            if message.startswith('Reading feature sample'):
                self.assertEqual(f['features'].reads,sum(p.startswith('Reading feature sample') for p in phases))
            phases.append(message)
        r=inspect(f, {'imgid':{10,20,30,40,50},'cocoid':{1,2,3,4,5}},progress=progress)
        self.assertTrue(r['root_model_id_matches_required'])
        self.assertFalse(r['encoder_identity_verified'])
        self.assertTrue(r['id_namespace_checks']['imgid']['exact_match'])
        self.assertFalse(r['id_namespace_checks']['cocoid']['exact_match'])
        self.assertEqual(f['features'].reads,3)
        self.assertEqual(f['imgids'].reads,1)
        self.assertEqual(len(phases),5)
    def test_wrong_shape_nonfinite_and_zero_are_visible(self):
        f=File(MODEL,width=512)
        f['features'].values[0]=0
        f['features'].values[-1,0,0]=np.nan
        r=inspect(f)
        self.assertFalse(r['raw_B32_shape_compatible'])
        self.assertTrue(r['feature_samples'][0]['all_zero'])
        self.assertFalse(r['feature_samples'][-1]['finite'])
    def test_metadata_only_for_oversized_or_non_numeric_payload(self):
        f=File();f['features']=Dataset(np.array(['x','y']))
        r=inspect(f)
        self.assertEqual(f['features'].reads,0)
        self.assertEqual(r['feature_rows_read'],0)
        self.assertEqual(plain(np.array([b'abc'])),['abc'])

if __name__=='__main__':unittest.main(verbosity=2)
