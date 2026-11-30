"""Synthetic NumPy/static checks only. No Torch, models, real cache, or metric scorer."""
import ast
from contextlib import nullcontext
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import symtable
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

HERE=Path(__file__).resolve().parent
if (HERE.parent/'clip_patch_baseline').is_dir():
    sys.path.extend([str(HERE.parent/'clip_patch_baseline'),str(HERE.parent/'csa_paper'),
                     str(HERE.parent/'prompt_region_coverage'),str(HERE.parent/'prompt_region_train_audit'),str(HERE.parents[1])])
import experiment_data as d
from semantic_data import record_arrays


def native(count=1):
    return dict(coco_id=5,filename='x.jpg',group='val',roi_count=20,source_mode='object_only',counts={},relations=[],
        objects=[dict(instance_id='n'+str(i),label='person',roi=i,text='a person',bbox=[0,0,.2,1],roi_bbox=[0,0,.2,1]) for i in range(count)])


class Checks(unittest.TestCase):
    def test_selection_threshold_order_newclass_and_no_mutation(self):
        original=native();before=deepcopy(original)
        regions=[dict(roi=4,label='dog',confidence=.8,bbox=[.3,0,.5,1]),
                 dict(roi=3,label='cat',confidence=.8,bbox=[.6,0,.8,1]),
                 dict(roi=7,label='bird',confidence=.699,bbox=[.8,0,1,1]),
                 dict(roi=8,label='person',confidence=.99,bbox=[.8,0,1,1]),
                 dict(roi=9,label='cat',confidence=.75,bbox=[.8,0,1,1])]
        changed,receipt=d.supplement(original,regions,['a person','a dog','a cat','a bird'])
        self.assertEqual([o['label'] for o in changed['objects']],['person','cat','dog'])
        self.assertEqual(original,before);self.assertEqual(receipt['skipped']['below_confidence'],1)
        self.assertEqual(changed['relations'],original['relations'])

    def test_cap_and_missing_text_and_duplicate_boxes(self):
        candidate=dict(roi=12,label='dog',confidence=.9,bbox=[.4,0,.6,1])
        row=native(8);self.assertEqual(d.supplement(row,[candidate],['a person','a dog'])[0],row)
        row=native(7);out,_=d.supplement(row,[candidate,dict(candidate,roi=13,label='cat',bbox=[.7,0,.9,1])],['a person','a dog','a cat'])
        self.assertEqual(len(out['objects']),8)
        row=native();out,receipt=d.supplement(row,[candidate],['a person'])
        self.assertEqual(out,row);self.assertEqual(receipt['skipped']['missing_existing_text_embedding'],1)
        _,receipt=d.supplement(row,[dict(candidate,bbox=row['objects'][0]['roi_bbox'])],['a person','a dog'])
        self.assertEqual(receipt['skipped']['near_duplicate_box'],1)

    def test_prediction_schema_rejects_reference_and_GT_fields(self):
        for field in ('captions','references','annotations','gt_boxes'):
            row=native();row[field]=['irrelevant']
            with self.assertRaises(ValueError):d.supplement(row,[],['a person'])

    def test_native_slots_and_all_relation_arrays_exact(self):
        row=native();row['objects'].append(dict(instance_id='n2',label='horse',roi=1,text='a horse',bbox=[.2,0,.4,1],roi_bbox=[.2,0,.4,1]))
        row['relations']=[dict(subject_instance='n0',object_instance='n2',text='a person riding a horse',geometry=[0.]*8)]
        texts=['a person','a horse','a person riding a horse','a dog'];a=record_arrays(row,texts)
        edited,receipt=d.supplement(row,[dict(roi=8,label='dog',confidence=.9,bbox=[.7,0,.9,1])],texts)
        b=record_arrays(edited,texts);d.check_preserved(a,b,2)
        self.assertEqual(edited['objects'][:2],row['objects']);self.assertEqual(edited['relations'],row['relations'])
        bad={k:v.copy() for k,v in b.items()};bad['relation_geometry'][0,0]=1
        with self.assertRaises(AssertionError):d.check_preserved(a,bad,2)

    def test_mount_valid_only_with_mock_headers_and_fixture_archive(self):
        import io,tarfile,zipfile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);dataset=root/'dataset';dataset.mkdir();out=root/'out';out.mkdir()
            java=io.BytesIO()
            with tarfile.open(fileobj=java,mode='w:gz') as archive:
                raw=b'fixture-not-executable';info=tarfile.TarInfo('jre/bin/java');info.size=len(raw);archive.addfile(info,io.BytesIO(raw))
            blobs={'vocabulary.json':b'[]','test_lock.json':b'{}','test_references.json':b'[]','reference_ptb.json':b'{}',
                   'java8.tar.gz':java.getvalue(),'chair.py':b'# fixture','chair.pkl':b'fixture','valid/patches.npy':b''}
            digests={k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}
            receipt=json.dumps(dict(files_sha256=digests)).encode();receipt_sha=hashlib.sha256(receipt).hexdigest()
            expected=dict(ids_sha256='ids',parts=[dict(part=0,receipt_sha256=receipt_sha)])
            part=dict(expected['parts'][0],files={n:dict(sha256=h,bundle='cache_metadata_zip.bin',member='part0/'+n) for n,h in digests.items()})
            part['files']['valid/patches.npy']={'sha256':digests['valid/patches.npy'],'file':'part0_valid_patches.npy'}
            (dataset/'part0_valid_patches.npy').write_bytes(b'')
            with zipfile.ZipFile(dataset/'cache_metadata_zip.bin','w') as archive:
                archive.writestr('part0/scst_cache_receipt.json',receipt)
                for n,b in blobs.items():
                    if n!='valid/patches.npy':archive.writestr('part0/'+n,b)
            manifest=dict(schema='csa_scst_full_dataset_v1',train_images=113287,valid_images=5000,test_used=False,
                          ordered_train_ids_sha256='ids',parts=[part],bundle_sha256=d.sha(dataset/'cache_metadata_zip.bin'))
            (dataset/'cache_manifest.json').write_text(json.dumps(manifest))
            original_read=d.read
            def read(path):return expected if Path(path).name=='CACHE_PARTS.json' else original_read(path)
            fake=SimpleNamespace(shape=(5000,196,768),dtype=np.float16,offset=0,nbytes=0)
            cfg=dict(cache_root=str(dataset),output=str(out),metadata_root=str(root/'metadata'),chair=str(root/'chair'))
            # Windows host cannot create symlinks without a system privilege; use a fixture-only hard link.
            links=patch.object(Path,'symlink_to',lambda self,src:os.link(src,self)) if os.name=='nt' else nullcontext()
            with links,patch.object(d,'read',read),patch.object(d,'VOCAB_SHA',digests['vocabulary.json']),patch.object(d.np,'load',return_value=fake):
                d.mount_valid(cfg)
            self.assertTrue((Path(cfg['stage'])/'patches.npy').is_file())
            if os.name!='nt':self.assertTrue((Path(cfg['stage'])/'patches.npy').is_symlink())
            self.assertFalse((root/'metadata/train').exists());self.assertEqual(json.loads((out/'cache_binding.json').read_text())['TRAIN_arrays_staged'],False)

    def test_checkpoint_guard_uses_exact_SHA_without_binary_load(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/'pilot_checkpoint.bin';path.write_bytes(b'wrong')
            with self.assertRaises(ValueError):d.checkpoint_file(root)
            with patch.object(d,'CHECKPOINT_SHA',d.sha(path)):self.assertEqual(d.checkpoint_file(root),path)

    def test_saved_caption_comparison_math_and_unchanged_input_guard(self):
        import score_compare as scorer
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);ids=list(range(1000));changed=ids[:100]
            (root/'cohort.json').write_text(json.dumps(dict(valid_ids=ids,changed_ids=changed)))
            (root/'VALID_LOCK.json').write_text(json.dumps(dict(native_caption_pairs_sha256='fixture')))
            for arm in ('native','supplement'):
                dest=root/arm;dest.mkdir()
                captions=[dict(coco_id=i,caption='a dog' if arm=='native' or i not in changed else 'a dog and a cat') for i in ids]
                (dest/'captions.json').write_text(json.dumps(captions))
                (dest/'worker.json').write_text(json.dumps(dict(complete=True,weights_unchanged=True,images=1000,source_checkpoint_sha256=d.CHECKPOINT_SHA,model_tensor_sha256='same')))
                (dest/'preflight.json').write_text(json.dumps(dict(patch_batch_sha256='same')))
                (dest/'metrics.json').write_text(json.dumps(dict(metrics=dict(CIDEr=1. if arm=='native' else 1.01,CHAIRs=0.,mean_words=2.))))
                (dest/'cider_per_image.json').write_text(json.dumps([dict(coco_id=i,CIDEr=1.+(.1 if arm=='supplement' and i in changed else 0.)) for i in ids]))
                (dest/'chair_output.json').write_text(json.dumps(dict(sentences=[dict(image_id=i,mscoco_hallucinated_words=[]) for i in ids])))
            with patch.object(scorer,'__file__',str(root/'score_compare.py')),patch('builtins.print'):
                scorer.compare(dict(output=str(root)))
            result=json.loads((root/'comparison.json').read_text())
            self.assertEqual(result['changed_captions'],100);self.assertTrue(result['numerical_continue_gate'])
            self.assertEqual(result['unchanged_input_caption_differences'],[])
            self.assertGreater(result['paired_CI95']['CIDEr'][0],0.)

    def test_notebook_hashes_closure_no_optimizer_and_global_symbols(self):
        target=HERE/'YOLO_OBJECT_SUPPLEMENT_V202_VALID1000_2GPU.ipynb'
        if not target.is_file():self.skipTest('Host notebook packaging-only check')
        nb=json.loads(target.read_text(encoding='utf-8'));values={}
        code='\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code')
        for node in ast.parse(code).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                try:values[node.targets[0].id]=ast.literal_eval(node.value)
                except (TypeError,ValueError):pass
        payload=values['SOURCE_PAYLOADS']
        for name,text in payload.items():
            self.assertEqual(hashlib.sha256(text.encode()).hexdigest(),values['SOURCE_SHA256'][name])
            if name.endswith('.py'):compile(text,name,'exec')
        self.assertTrue({'bank_layers.py','csa_patch_model.py','semantic_data.py','patch_beam.py','experiment_data.py','coverage_data.py','captioning/upt_prompts.py'}<=set(payload))
        for text in (payload['run_compare.py'],payload['score_compare.py']):
            self.assertNotIn('.backward(',text);self.assertNotIn('torch.optim',text)
        for cell in nb['cells']:
            if cell['cell_type']=='code':
                compile(''.join(cell['source']),'cell','exec');self.assertEqual(cell['outputs'],[]);self.assertIsNone(cell['execution_count'])
        table=symtable.symtable(code,'nb','exec');defined={s.get_name() for s in table.get_symbols() if s.is_assigned() or s.is_imported()}
        import builtins
        for child in table.get_children():
            for s in child.get_symbols():
                if s.is_referenced() and s.is_global():self.assertIn(s.get_name(),defined|set(dir(builtins)))
        self.assertNotIn('run_pilot.py',payload);self.assertNotIn('null_attention.py',payload)


if __name__=='__main__':unittest.main(verbosity=2)
