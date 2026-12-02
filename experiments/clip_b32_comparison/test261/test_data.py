"""CPU metadata/mock-H5 tests, no models, API or metric scorers."""
import ast
import copy
import hashlib
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import baseline_test_data as d

class Features:
    def __init__(self,array):self.array=array;self.shape=array.shape;self.dtype=array.dtype;self.reads=[]
    def __getitem__(self,key):self.reads.append(key);return self.array[key]

class FakeH5(dict):
    def __init__(self):
        raw=np.stack([np.full((50,768),v,np.float16) for v in (3,7)]);raw[:,0]=99
        super().__init__(features=Features(raw),imgids=np.array([41,42],np.int64))
        self.attrs=dict(feature_layout='features[i] belongs to imgids[i]')
    def __enter__(self):return self
    def __exit__(self,*args):pass

class Checks(unittest.TestCase):
    def test_frozen_v261_checkpoint_cohort_and_decode(self):
        gold=d.lock();self.assertEqual(len(gold['expected_test_ids']),5000)
        self.assertEqual((gold['source_version'],gold['epoch'],gold['updates']),('ducanh2403/2-vi-cai-kia-qua-nhieu/261',10,177110))
        for key,value in [('source_version','ducanh2403/2-vi-cai-kia-qua-nhieu/262'),('checkpoint_sha256','0'*64),('epoch',9),('seed',43),('beam_width',4),('max_new_tokens',21),('reranking',True)]:
            wrong=copy.deepcopy(gold);wrong[key]=value
            with self.assertRaises(ValueError):d.validate_lock(wrong)

    def test_exact_file_selection_no_latest(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'best.bin';p.write_bytes(b'fixture')
            with patch.object(d,'CHECKPOINT_SHA',d.sha(p)):
                self.assertEqual(d.checkpoint(p.parent),p)
                p.write_bytes(b'wrong')
                with self.assertRaises(ValueError):d.checkpoint(p.parent)

    def test_checkpoint_state_acceptance_and_rejections(self):
        sealed=d.read(d.HERE/'BASELINE_TRAINING_LOCK.json')
        state=dict(epoch=11,batch_cursor=0,phase='train',updates=177110,caption_events=5667470,best_epoch=10,
            best_CIDEr=sealed['best_VALID_CIDEr'],history=[dict(epoch=i) for i in range(1,11)])
        identity=dict(method=d.METHOD,seed=42,epochs=10,global_batch=32,dropout=.2,decoder_layers=3,
            semantic_conditioning=False,sharing=False,sampler='image_grouped_42_plus_epoch',feature_profile=dict(patches=49,raw_tokens=50),
            source=dict(commit=d.lock()['training_commit'],sha256=copy.deepcopy(sealed['source_sha256'])))
        weights={f'core.decoder.0.fixture{i}':SimpleNamespace(shape=(1,)) for i in range(76)}
        weights['core.embedding.weight']=SimpleNamespace(shape=(10000,512));ck=dict(state=state,identity=identity,model=weights)
        self.assertEqual(d.validate_checkpoint_state(ck)['epoch'],10)
        for group,key,value in [('state','updates',159399),('state','best_epoch',9),('identity','seed',43),('identity','method','B16'),('identity','decoder_layers',4)]:
            bad=copy.deepcopy(ck);bad[group][key]=value
            with self.assertRaises(ValueError):d.validate_checkpoint_state(bad)
        for key,value in [('patches',196),('raw_tokens',197)]:
            bad=copy.deepcopy(ck);bad['identity']['feature_profile'][key]=value
            with self.assertRaises(ValueError):d.validate_checkpoint_state(bad)
        bad=copy.deepcopy(ck);bad['identity']['source']['sha256']['visual_only_model.py']='0'*64
        with self.assertRaises(ValueError):d.validate_checkpoint_state(bad)

    def test_TEST_only_mapping_CLS_bytes_and_missing_model_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/'test_visual_features.h5';path.write_bytes(b'mock');stage=root/'stage';stage.mkdir()
            f=FakeH5();rows=[dict(imgid=42,cocoid=100),dict(imgid=41,cocoid=900)]
            with patch.object(d,'TEST_PATH',path),patch.dict(sys.modules,{'h5py':SimpleNamespace(File=lambda *a,**k:f)}):
                receipt=d.stage_test_features(dict(visual_h5=str(path),output=str(root)),rows,stage)
            x=np.load(stage/'patches.npy',allow_pickle=False)
            self.assertEqual(x.shape,(2,49,768));self.assertTrue((x[0]==7).all());self.assertTrue((x[1]==3).all())
            self.assertTrue(receipt['cls_removed']);self.assertFalse(receipt['encoder_independently_verified'])
            self.assertIn('User-declared',receipt['identity_basis']);self.assertEqual(len(f['features'].reads),1)
            self.assertEqual(receipt['selected_TEST_rows'],2)

    def test_wrong_H5_namespace_shape_model_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/'test_visual_features.h5';path.write_bytes(b'mock');stage=root/'stage';stage.mkdir()
            cfg=dict(visual_h5=str(path),output=str(root));rows=[dict(imgid=42),dict(imgid=41)]
            mutations=[lambda f:f.__setitem__('imgids',np.array([100,900])),lambda f:f.__setitem__('imgids',np.array([41,41])),
                lambda f:f.attrs.update(model_id='openai/clip-vit-base-patch16'),lambda f:f.attrs.update(complete=False),
                lambda f:f.__setitem__('features',Features(np.ones((2,197,768),np.float16))),
                lambda f:f.__setitem__('features',Features(np.ones((2,50,768),np.float32))),
                lambda f:f['features'].array.__setitem__((0,1,0),np.nan),lambda f:f['features'].array.__setitem__((0,slice(1,None)),0)]
            for mutate in mutations:
                f=FakeH5();mutate(f)
                with patch.object(d,'TEST_PATH',path),patch.dict(sys.modules,{'h5py':SimpleNamespace(File=lambda *a,**k:f)}):
                    with self.assertRaises(ValueError):d.stage_test_features(cfg,rows,stage)
            with self.assertRaises(ValueError):d.stage_test_features({**cfg,'visual_h5':str(root/'train_visual_features.h5')},rows,stage)

    def test_full_prepare_and_load_receipts_without_TRAIN_VALID_features(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);out=root/'out';out.mkdir();path=root/'test_visual_features.h5';path.write_bytes(b'mock');weights=root/'best.bin';weights.write_bytes(b'ck')
            words=['<pad>','<bos>','<eos>','<unk>','a','dog'];d.save(root/'words.json',words)
            rows=[dict(imgid=42,cocoid=100,sentences=[dict(tokens=['a','dog'],raw='a dog')]),dict(imgid=41,cocoid=900,sentences=[dict(tokens=['a','dog'],raw='a dog')])]
            dataset=root/'dataset.json';d.save(dataset,dict(images=[]));cfg=dict(matched_baseline=True,semantic=False,visual_h5=str(path),output=str(out),stage=str(root/'stage'),dataset_json=str(dataset),checkpoint_root=str(weights))
            gold=d.lock();gold['expected_test_ids']=[100,900];f=FakeH5();original_read=d.read
            def read(p):return dict(vocabulary_sha256=d.sha(root/'words.json')) if Path(p).name=='SMOKE_SOURCE.json' else original_read(p)
            with patch.object(d,'read',side_effect=read),patch.object(d,'lock',return_value=gold),patch.object(d,'checkpoint',return_value=weights),patch.object(d,'DATA_SHA',d.sha(dataset)),patch.object(d,'vocabulary',return_value=words),patch.object(d.shared,'selected_test_rows',return_value=rows),patch.object(d,'TEST_PATH',path),patch.dict(sys.modules,{'h5py':SimpleNamespace(File=lambda *a,**k:f)}):
                d.prepare(cfg)
                with patch.object(d,'validate_lock',side_effect=lambda x:x):
                    # Full load intentionally requires5000 rows; receipt refuses the tiny mock cohort.
                    with self.assertRaises(ValueError):d.load(cfg)
                    with patch.object(d,'TEST_SIZE',2):
                        arrays,loaded_words,_,_=d.load(cfg)
                        self.assertEqual(loaded_words,words);self.assertEqual(arrays['patches'].shape,(2,49,768))
                        for value in arrays.values():value._mmap.close()
                        with open(root/'stage/ids.npy','ab') as stream:stream.write(b'changed')
                        with self.assertRaisesRegex(ValueError,'Changed staged TEST data'):d.load(cfg)
                receipt=d.read(out/'stage_receipt.json');self.assertFalse(receipt['TRAIN_VALID_features_read'])
                self.assertEqual(receipt['images'],2);self.assertEqual(receipt['caption_events'],2)
                self.assertEqual(d.read(out/'test_references.json')[0]['coco_id'],100)
                self.assertEqual(np.load(root/'stage/ids.npy').tolist(),[100,900])

    def test_runtime_and_source_scope(self):
        for build in ('2.11.0+cpu','2.12.0+cu130'):
            with self.assertRaises(RuntimeError):d.runtime_policy('2.11.0+cu128',build)
        source=(d.HERE/'run_csa_per_caption_test.py').read_text(encoding='utf-8');ast.parse(source)
        for bad in ('backward(', 'torch.optim', 'optimizer.step(', 'model.train('):self.assertNotIn(bad,source)
        self.assertIn('model.load_state_dict',source);self.assertIn('strict=True',source);self.assertIn('model.requires_grad_(False)',source)
        self.assertNotIn('torch',sys.modules);self.assertNotIn('pycocoevalcap',sys.modules)

if __name__=='__main__':unittest.main(verbosity=2)
