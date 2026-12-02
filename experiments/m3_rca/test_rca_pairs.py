"""Pure NumPy/metadata tests. Can also run in Kaggle before importing neural modules."""
import unittest
from unittest.mock import patch
import json
from pathlib import Path
import tempfile
import numpy as np
import rca_pairs
from rca_pairs import choose_pairs,normalized_projection,prompt_categories,stage_pairs,PAIR_FILES,SCHEMA,WEIGHTS_SHA,MODEL_REVISION,sha

class Checks(unittest.TestCase):
    def test_pair_filter_locality_and_rank(self):
        roi=[0,0,.4,.4];gt=[(1,roi,0),(2,[.6,.6,.9,.9],0)]
        pairs=choose_pairs(roi,1,gt,{1:.3,2:.2},{1:0,2:1},{1:'person',2:'dog'})
        self.assertEqual(len(pairs),1);self.assertEqual(pairs[0][0],1)
        self.assertEqual(choose_pairs(roi,1,gt,{1:.1,2:.2},{1:0,2:1},{1:'person',2:'dog'}),[])
    def test_absence_crowd_overlap_and_positive_support(self):
        roi=[0,0,.4,.4];scores={1:.3,2:.1};texts={1:0,2:1};names={1:'person',2:'dog'}
        cases=[[(1,roi,0)],[(1,roi,0),(2,roi,0)],[(1,roi,0),(2,[.7,.7,.9,.9],1)],[(1,[.7,.7,.9,.9],0),(2,[.6,.6,.9,.9],0)]]
        for gt in cases:self.assertEqual(choose_pairs(roi,1,gt,scores,texts,names),[])
    def test_semantic_ambiguity_and_top3(self):
        roi=[0,0,.4,.4];names={1:'car',2:'truck',3:'dog',4:'cat',5:'bird',6:'horse'}
        gt=[(1,roi,0)]+[(k,[.7,.7,.9,.9],0) for k in range(2,7)]
        pairs=choose_pairs(roi,1,gt,{k:.5-.04*k for k in names},{k:k for k in names},names)
        self.assertEqual([p[0] for p in pairs],[3,4,5])
    def test_projection_normalizes_not_softmax(self):
        x=np.arange(24,dtype=np.float32).reshape(3,8);w=np.ones(8);b=np.zeros(8);p=np.eye(8)[:5]
        y=normalized_projection(x,w,b,p)
        np.testing.assert_allclose(np.linalg.norm(y,axis=-1),1,atol=1e-6)
        self.assertTrue((y<0).any())
    def test_only_exact_object_prompt_mapping(self):
        self.assertEqual(prompt_categories(['a person','a person riding a dog','an apple','a motorbike'],[dict(id=1,name='person'),dict(id=2,name='apple'),dict(id=3,name='motorcycle')]),{0:1,2:2,3:3})
    def test_relative_loss_direction_and_tail_normalization(self):
        softplus=lambda x:np.logaddexp(0,x)
        self.assertLess(softplus((.2-.8)/.1),softplus((.8-.2)/.1))
        rng=np.random.default_rng(42);weights=rng.random((27,8,3));losses=rng.random(weights.shape)
        weights[16:]=0 # Whole second rank can be empty.
        expected=(losses*weights).sum()/weights.sum()
        distributed=sum((losses[s]*weights[s]).sum()*2/weights.sum() for s in (slice(0,16),slice(16,27)))/2
        self.assertAlmostEqual(expected,distributed)

    def test_small_cache_staging_and_identity_rejections(self):
        # Real small NumPy files, fake full-data metadata only; no H5/Torch/scorer.
        for corruption in ('none','producer','order','padding','self_negative'):
            with self.subTest(corruption=corruption),tempfile.TemporaryDirectory() as td:
                base=Path(td);root=base/'cache';stage=base/'stage';out=base/'output'
                for folder in (root,stage,out):folder.mkdir()
                ids=np.arange(5,dtype=np.int64);neg=np.full((5,8,3),2,np.int16);weights=np.ones((5,8,3),np.float32)
                valid=np.ones((5,8),bool);positive=np.ones((5,8),np.int16)
                if corruption=='padding':valid[0,0]=False
                if corruption=='self_negative':neg[0,0,0]=1
                for name,value in zip(PAIR_FILES,(neg,weights,ids[::-1] if corruption=='order' else ids)):np.save(root/name,value)
                np.save(stage/'sem_object_valid.npy',valid);np.save(stage/'sem_object_text_id.npy',positive)
                sem=dict(prompt_cache={'a':'b'},bank_cache={'c':'d'},text_revision=MODEL_REVISION)
                meta=dict(semantic=sem,files_sha256={},dataset_sha256='data',feature_profile={'model':'B16'},sources=[])
                manifest=dict(schema=SCHEMA,producer_sha256={n:sha(Path(rca_pairs.__file__).with_name(n)) for n in ('rca_pairs.py','rca_annotations.py')},train_images=5,pairs=120,
                    heldout_labels_used=False,test_features_used=False,native_files=sem['prompt_cache'],bank_files=sem['bank_cache'],dataset_sha256='data',visual_profile=meta['feature_profile'],raw_sources=[],text_revision=MODEL_REVISION,teacher={'weights_sha256':WEIGHTS_SHA},candidate_train_text_ids=[1,2],files_sha256={n:sha(root/n) for n in PAIR_FILES})
                if corruption=='producer':manifest['producer_sha256']['rca_pairs.py']='wrong'
                (root/'rca_pairs_manifest.json').write_text(json.dumps(manifest),encoding='utf-8')
                with patch.object(rca_pairs,'TRAIN_IMAGES',5),patch.object(rca_pairs,'load_stage',return_value=({'ids':ids},None,meta)):
                    cfg=dict(stage=str(stage),output=str(out),rca_cache_root=str(root))
                    if corruption=='none':
                        stage_pairs(cfg);self.assertEqual(json.loads((stage/'manifest.json').read_text())['rca']['pairs'],120)
                    else:
                        with self.assertRaises(ValueError):stage_pairs(cfg)

if __name__=='__main__':unittest.main(verbosity=2)
