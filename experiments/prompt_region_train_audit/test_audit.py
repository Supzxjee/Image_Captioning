"""Host fixture/static checks only; no real audit, downloads, models or scorers."""
import ast
import builtins
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import symtable
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
from PIL import Image
import audit_data as d
import coco_annotations as coco
from review_page import create
from run_audit import fetch_image
from make_notebook import HERE,NAME


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nb=json.loads((HERE/NAME).read_text(encoding='utf-8'));cls.values={}
        for n in ast.parse(''.join(cls.nb['cells'][1]['source'])).body:
            if isinstance(n,ast.Assign) and isinstance(n.targets[0],ast.Name):
                try:cls.values[n.targets[0].id]=ast.literal_eval(n.value)
                except (TypeError,ValueError):pass

    def test_packaging_syntax_hashes_CPU_only_and_global_names(self):
        for i,c in enumerate(self.nb['cells']):
            if c['cell_type']=='code':
                compile(''.join(c['source']),f'cell{i}','exec');self.assertIsNone(c['execution_count']);self.assertEqual(c['outputs'],[])
        for name,source in self.values['SOURCE_PAYLOADS'].items():
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),self.values['SOURCE_SHA256'][name])
            if name.endswith('.py'):
                compile(source,name,'exec')
                imports=[]
                for node in ast.walk(ast.parse(source)):
                    if isinstance(node,ast.Import):imports.extend(a.name.split('.')[0] for a in node.names)
                    elif isinstance(node,ast.ImportFrom) and node.module:imports.append(node.module.split('.')[0])
                self.assertFalse(set(imports)&{'torch','transformers','pycocoevalcap','kaggle','kaggle_secrets'})
        symbols=symtable.symtable('\n'.join(''.join(c['source']) for c in self.nb['cells'] if c['cell_type']=='code'),'nb','exec')
        bound={s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}|set(vars(builtins))|{'__name__'}
        def check(scope):
            for s in scope.get_symbols():
                if s.is_global() and s.is_referenced():self.assertIn(s.get_name(),bound)
            for child in scope.get_children():check(child)
        check(symbols);self.assertEqual(self.nb['metadata']['kaggle']['accelerator'],'none')
        self.assertNotIn('torch',sys.modules)

    def test_original_source_locks_and_official_annotation_hashes(self):
        root=HERE.parents[1]
        old=json.loads((root/'experiments/csa_paper/FULL_PROMPT_FRESH_V175_RESULT.json').read_text(encoding='utf-8'))
        lock=json.loads((HERE/'PROMPT175_LOCK.json').read_text(encoding='utf-8'))
        self.assertEqual(lock['cache_receipt_sha256'],old['cache_receipt_sha256'])
        for n,h in lock['files'].items():self.assertEqual(h,old['cache_receipt']['payload_sha256'][n])
        source=(root/'experiments/csa_paper/run_grounding_audit.py').read_text(encoding='utf-8')
        for digest in (coco.ARCHIVE_SHA,*coco.MEMBERS.values()):self.assertIn(digest,source)

    def test_TRAIN_selection_deterministic_and_leakage_rejected(self):
        cohort=dict(train=list(range(113287)),val=list(range(200000,205000)),test=[])
        a=d.select_images(cohort);b=d.select_images(dict(cohort,train=list(reversed(cohort['train']))))
        self.assertEqual(a,b);self.assertEqual(len(set(a)),200);self.assertFalse(set(a)&set(cohort['val']))
        with self.assertRaises(ValueError):d.select_images(dict(cohort,val=list(range(5000))))
        with self.assertRaises(ValueError):d.select_images(dict(cohort,test=[999999]))
        with self.assertRaises(ValueError):d.select_images(dict(cohort,train=[1]*113287))

    def test_geometry_no_support_is_not_false_or_negative(self):
        self.assertAlmostEqual(d.iou([0,0,.5,.5],[0,0,.5,.5]),1)
        self.assertEqual(d.iou([0,0,.1,.1],[.9,.9,1,1]),0)
        with self.assertRaises(ValueError):d.box([0,0,0,.5])
        annotations=[dict(id=1,category_id=1,bbox=[0,0,40,40],iscrowd=0)]
        info=d.describe_box([0,0,.4,.4],'cat',annotations,{1:'dog'},100,100)
        self.assertFalse(info['supported']);self.assertEqual(info['top_any_class'][0]['category'],'dog')
        self.assertIn('UNCONFIRMED',info['interpretation'])
        crowded=d.describe_box([0,0,.4,.4],'dog',[dict(annotations[0],iscrowd=1)],{1:'dog'},100,100)
        self.assertFalse(crowded['supported']);self.assertEqual(crowded['same_class_crowd_annotations'],1)

    def fixture_pairs(self):
        obj=dict(instance_id='x',label='dog',text='a dog',bbox=[.1,0,.5,.4],roi_bbox=[.2,0,.6,.4],roi=0,confidence=.9)
        obj['IoU']=d.iou(obj['bbox'],obj['roi_bbox'])
        row=dict(coco_id=1,filename='COCO_train2014_000000000001.jpg',objects=[obj],relations=[])
        images={1:dict(width=100,height=100,file_name=row['filename'])}
        annotations={1:[dict(id=1,category_id=1,bbox=[0,0,40,40],iscrowd=0)]}
        return row,images,annotations,[dict(id=1,name='dog')]

    def test_actual_UPT_and_pooled_ROI_separate_and_relation_scope(self):
        row,images,ann,cats=self.fixture_pairs();objects,relations=d.measurements([row],images,ann,cats)
        self.assertEqual(objects[0]['annotation_status'],'UPT_only_supported')
        self.assertTrue(objects[0]['UPT_annotation']['supported']);self.assertFalse(objects[0]['ROI_annotation']['supported'])
        self.assertIsNone(objects[0]['human_label']);self.assertEqual(relations,[])
        row['objects'][0]['roi_bbox']=[.9,.9,1,1]
        with self.assertRaises(ValueError):d.measurements([row],images,ann,cats)

    def test_review_caps_and_enrichment_not_automatic_labels(self):
        objects=[dict(case_id=f'object/{i}/{j}',coco_id=i,kind='object',annotation_status=('both_supported' if j%2 else 'unconfirmed_both'),different_unique_GT_instances=False,human_label=None) for i in range(40) for j in range(8)]
        relations=[dict(case_id=f'relation/{i}/{j}',coco_id=i,kind='relation',human_label=None) for i in range(30) for j in range(3)]
        rows=d.review_selection(objects,relations)
        self.assertEqual(sum(r['kind']=='object' for r in rows),50);self.assertEqual(sum(r['kind']=='relation' for r in rows),20)
        self.assertLessEqual(max(Counter(r['coco_id'] for r in rows if r['kind']=='object').values()),2)
        self.assertEqual(len({r['coco_id'] for r in rows if r['kind']=='relation'}),20)
        self.assertTrue(all(r['human_label'] is None for r in rows))

    def test_stream_annotation_fixture_includes_physical_val_without_network(self):
        categories=[dict(id=i,name='category'+str(i)) for i in range(1,81)]
        fake=ModuleType('ijson');fake.items=lambda stream,selector,**kwargs:iter(json.load(stream)[selector.split('.')[0]])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);hashes={}
            for split,identity in (('train',1),('val',2)):
                content=dict(categories=categories,images=[dict(id=identity,file_name=f'COCO_{split}2014_{identity:012d}.jpg',width=100,height=100)],annotations=[dict(id=identity,image_id=identity,category_id=1,bbox=[0,0,10,10],iscrowd=0)])
                p=root/f'instances_{split}2014.json';p.write_text(json.dumps(content),encoding='utf-8');hashes[split]=d.sha(p)
            with patch.dict(sys.modules,{'ijson':fake}),patch.object(coco,'MEMBERS',hashes),patch.object(coco,'urlopen',side_effect=AssertionError('No network in host test')):
                images,ann,cats,receipt=coco.annotations_for({1,2},dict(output=str(root),coco_root=str(root)),float('inf'))
            self.assertEqual(set(images),{1,2});self.assertEqual(len(cats),80);self.assertTrue(receipt['direct_files'])

    def test_local_image_and_offline_HTML_fixture_no_network_or_prefilled_answers(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);(root/'train2014').mkdir();out=root/'out';(out/'images').mkdir(parents=True)
            name='COCO_train2014_000000000001.jpg';Image.new('RGB',(100,100),(100,150,200)).save(root/'train2014'/name)
            meta=dict(file_name=name,width=100,height=100)
            with patch('run_audit.urlopen',side_effect=AssertionError('No network in fixture')):
                receipt=fetch_image(1,meta,root,out,float('inf'))
            self.assertTrue(receipt['ok'])
            row,images,ann,cats=self.fixture_pairs();objects,_=d.measurements([row],images,ann,cats)
            objects[0]['native_text']='a dog </script><script>unsafe</script>'
            create(objects,{'1':receipt},out,'fixture-cohort')
            html=(out/'review.html').read_text(encoding='utf-8')
            self.assertIn('data:image/jpeg;base64,',html);self.assertNotIn('</script><script>unsafe',html)
            self.assertIn('native_prompt_region_train_labels.json',html);self.assertIn("label:''",html)
            self.assertEqual(html.count('<script>'),1)


if __name__=='__main__':
    result=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromTestCase(Checks))
    (HERE/'CHECKS.json').write_text(json.dumps(dict(tests=result.testsRun,passed=result.wasSuccessful(),failures=len(result.failures),errors=len(result.errors),
         scope='AST/hash/cohort/geometry, direct-annotation and synthetic JPEG/HTML fixtures only',
         actual_Kaggle_data_audit_models_downloads_or_scorers_executed=False),indent=2)+'\n',encoding='utf-8')
    raise SystemExit(0 if result.wasSuccessful() else 1)
