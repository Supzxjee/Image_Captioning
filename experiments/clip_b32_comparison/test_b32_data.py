"""Author/Kaggle NumPy and mock-H5 checks. Never imports Torch."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import b32_data as b
import full_data as base
from patch_data import check_features
from semantic_data import box_weights


class Features:
    def __init__(self, array, reads):
        self.array=array;self.reads=reads;self.shape=array.shape;self.dtype=array.dtype
        self.chunks=(1,)+array.shape[1:];self.compression=None
    def __getitem__(self, item):
        self.reads.append(item);return self.array[item]


class File(dict):
    def __init__(self, ids, values, reads):
        super().__init__(imgids=np.asarray(ids,np.int64),features=Features(values,reads))
        self.attrs=dict(model_id=b.MODEL,feature_layout='features[i] belongs to imgids[i]')
    def __enter__(self):return self
    def __exit__(self,*a):pass
    def close(self):pass


class Checks(unittest.TestCase):
    def test_cls_removed_once_and_49th_patch_preserved(self):
        x=np.ones((2,50,768),np.float16);x[:,0]=99
        y=check_features(x);self.assertEqual(y.shape,(2,49,768));self.assertTrue((y==1).all())
        x=np.ones((2,49,768),np.float16);x[:,0]=7
        np.testing.assert_array_equal(check_features(x),x)
        for shape in [(2,48,768),(2,197,768),(2,49,512)]:
            with self.assertRaises(ValueError):check_features(np.ones(shape,np.float16))
        x[0,0,0]=np.nan
        with self.assertRaises(ValueError):check_features(x)
        with self.assertRaises(ValueError):check_features(np.zeros((1,50,768),np.float16))

    def test_headers_reject_model_layout_dtype_and_crop(self):
        f=File([1,2],np.ones((2,50,768),np.float16),[])
        self.assertEqual(b.check_header(f,2),50)
        for key,value in [('model_id','openai/clip-vit-base-patch16'),('feature_layout','unknown'),('complete',False),('metadata_json',json.dumps(dict(center_crop=True)))]:
            with patch.dict(f.attrs,{key:value}):
                with self.assertRaises(ValueError):b.check_header(f,2)
        with self.assertRaises(ValueError):b.check_header(f,3)
        f['features']=Features(np.ones((2,49,768),np.float32),[])
        with self.assertRaises(ValueError):b.check_header(f,2)

    def test_fractional_seven_grid_and_shared_boundary(self):
        w=box_weights([0,0,1,1]);self.assertEqual(w.shape,(49,))
        np.testing.assert_allclose(w,np.full(49,1/49),rtol=0,atol=1e-8)
        w=box_weights([0,0,1/7,1/7]);self.assertEqual(np.flatnonzero(w).tolist(),[0]);self.assertEqual(float(w[0]),1)
        a=box_weights([0,0,.5,1]).reshape(7,7);c=box_weights([.5,0,1,1]).reshape(7,7)
        self.assertTrue((a[:,3]>0).all() and (c[:,3]>0).all())
        self.assertFalse(a[:,4:].any());self.assertFalse(c[:,:3].any())
        np.testing.assert_allclose(a+c,np.full((7,7),2/49),rtol=0,atol=1e-8)

    def test_missing_model_requires_reviewed_snapshot_and_rejects_changes(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'train_visual_features.h5';p.write_bytes(b'mock h5')
            x=np.ones((3,50,768),np.float16);f=File([1,2,3],x,[])
            del f.attrs['model_id']
            spec=dict(path=str(p),bytes=p.stat().st_size,shape=[3,50,768],dtype='float16',
                imgids_sha256=hashlib.sha256(f['imgids'].tobytes()).hexdigest(),
                samples=[dict(row=i,sha256=hashlib.sha256(x[i].tobytes()).hexdigest()) for i in range(3)])
            receipt=dict(declared_model=b.MODEL,files=[spec])
            with self.assertRaises(ValueError):b.check_header(f,3)
            with patch.object(b,'read',return_value=receipt):
                self.assertTrue(b.reviewed_cache_identity(p,f,3))
                self.assertEqual(b.check_header(f,3,reviewed_identity=True),50)
                with self.assertRaises(ValueError):b.reviewed_cache_identity(p.with_name('foreign.h5'),f,3)
                p.write_bytes(b'changed size')
                with self.assertRaisesRegex(ValueError,'size/shape'):b.reviewed_cache_identity(p,f,3)
                p.write_bytes(b'mock h5')
                f['imgids'][0]=9
                with self.assertRaisesRegex(ValueError,'imgids'):b.reviewed_cache_identity(p,f,3)
                f['imgids'][0]=1;x[1,0,0]=2
                with self.assertRaisesRegex(ValueError,'sample'):b.reviewed_cache_identity(p,f,3)
                x[1,0,0]=1
                for key,value in [('model_id','openai/clip-vit-base-patch16'),('complete',False),('metadata_json',json.dumps(dict(center_crop=True)))]:
                    with patch.dict(f.attrs,{key:value}):
                        with self.assertRaises(ValueError):b.reviewed_cache_identity(p,f,3)
                f['features']=Features(np.ones((3,197,768),np.float16),[])
                with self.assertRaises(ValueError):b.reviewed_cache_identity(p,f,3)

    def test_original_schedule_and_tail_unchanged(self):
        self.assertEqual((base.TRAIN_IMAGES,base.TRAIN_EVENTS,base.VALID_IMAGES,base.VALID_EVENTS,base.STEPS,base.EPOCHS),(113287,566747,5000,25010,17711,10))
        self.assertEqual(base.STEPS*10,177110)
        self.assertAlmostEqual(base.learning_rate(1),8e-6)
        self.assertAlmostEqual(base.learning_rate(base.STEPS),1e-4)
        self.assertAlmostEqual(base.learning_rate(base.STEPS*10),1e-5)
        self.assertEqual(base.TRAIN_EVENTS%32,27)

    def test_imgid_mapping_lazy_read_hash_guard_and_no_TEST(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'out';out.mkdir();stage=root/'stage'
            rows=[]
            for i,split in enumerate(['train','train','restval','val','test'],1):
                rows.append(dict(imgid=i,cocoid=1000+i,filename=f'{1000+i}.jpg',split=split,sentences=[dict(tokens=['a','cat'],raw='a cat')]*(3 if split=='val' else 2)))
            source=root/'dataset.json';b.save(source,dict(images=rows))
            train=root/'train_visual_features.h5';val=root/'val_visual_features.h5'
            train.write_bytes(b'mock train');val.write_bytes(b'mock val');reads=[];opened=[]
            raw_train=np.stack([np.full((50,768),i,np.float16) for i in [3,1,2]]);raw_train[:,0]=99
            raw_val=np.full((1,50,768),4,np.float16);raw_val[:,0]=99
            handles={str(train):File([3,1,2],raw_train,reads),str(val):File([4],raw_val,reads)}
            def opened_file(p,*a,**k):opened.append(str(p));return handles[str(p)]
            words=['<pad>','<bos>','<eos>','<unk>','a','cat'];b.save(root/'words.json',words)
            orig=b.read
            receipt=dict(declared_model=b.MODEL,files=[dict(path=path,bytes=Path(path).stat().st_size,
                shape=list(handle['features'].shape),dtype='float16',
                imgids_sha256=hashlib.sha256(handle['imgids'].tobytes()).hexdigest(),
                samples=[dict(row=i,sha256=hashlib.sha256(handle['features'].array[i].tobytes()).hexdigest())
                         for i in sorted({0,len(handle['imgids'])//2,len(handle['imgids'])-1})])
                for path,handle in handles.items()])
            def read(p):
                if Path(p).name=='B32_REVIEWED_CACHE.json':return receipt
                return dict(vocabulary_sha256=b.sha(root/'words.json')) if Path(p).name=='SMOKE_SOURCE.json' else orig(p)
            cfg=dict(stage=str(stage),output=str(out),dataset_json=str(source),visual_files=[str(train),str(val)])
            with patch.dict(sys.modules,{'h5py':SimpleNamespace(File=opened_file)}),patch.object(b,'read',side_effect=read),patch.object(b,'DATA_SHA',b.sha(source)),patch.object(b,'COUNTS',dict(train=2,restval=1,val=1,test=1)),patch.object(b,'vocabulary',return_value=words),patch.object(base,'TRAIN_IMAGES',3),patch.object(base,'TRAIN_EVENTS',6),patch.object(base,'VALID_IMAGES',1),patch.object(base,'VALID_EVENTS',3):
                b.prepare(cfg);d,_,m=base.load_stage(stage)
                self.assertEqual(d['ids'].tolist(),[1001,1002,1003,1004])
                self.assertEqual(d['locations'].tolist(),[[0,1],[0,2],[0,0],[1,0]])
                self.assertEqual(d['sequences'].shape,(9,54));self.assertFalse(m['test_features_used'])
                self.assertEqual(m['feature_profile']['raw_tokens'],50)
                for handle in handles.values():del handle.attrs['model_id']
                b.prepare({**cfg,'stage':str(root/'reviewed_stage')})
                reviewed,_,reviewed_meta=base.load_stage(root/'reviewed_stage')
                self.assertTrue(all(s['model_identity_basis']=='user declaration + reviewed snapshot fingerprints' for s in reviewed_meta['sources']))
                for value in reviewed.values():value._mmap.close()
                for handle in handles.values():handle.attrs['model_id']=b.MODEL
                reads.clear();r=b.FeatureReader(stage,capacity=1)
                np.testing.assert_array_equal(r.get(0),np.full((49,768),1,np.float16))
                self.assertEqual(reads,[1]);r.get(0);self.assertEqual(reads,[1])
                r.get(2);self.assertEqual(reads,[1,0]);r.close()
                raw_train[1,1,0]=9
                r=b.FeatureReader(stage)
                with self.assertRaises(ValueError):r.get(0)
                r.close()
                self.assertEqual(set(opened),{str(train),str(val)})
                self.assertNotIn(1005,d['ids']);self.assertNotIn('torch',sys.modules)
                for x in d.values():x._mmap.close()
                # Exercise the actual join refusal, not just a set comparison.
                for suffix,bad in [('coco_namespace',[1003,1001,1002]),('TEST_leak',[3,1,5]),('duplicate',[3,1,1])]:
                    handles[str(train)]['imgids']=np.asarray(bad,np.int64)
                    bad_cfg={**cfg,'stage':str(root/suffix)}
                    with self.assertRaisesRegex(ValueError,'Karpathy imgid split'):b.prepare(bad_cfg)


if __name__=='__main__':unittest.main(verbosity=2)
