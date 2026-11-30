"""Small host fixture/static checks. No real data audit, Torch or model."""
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import symtable
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
if (HERE.parent / 'prompt_region_train_audit').is_dir():
    sys.path.extend([str(HERE.parent / 'prompt_region_train_audit'), str(HERE.parent / 'csa_paper'), str(HERE.parents[1])])
import coverage_data as d
from prompt_adapter_data import join_entry


def fixture():
    objects = [dict(index=i, instance_id='obj' + str(i), label=label, confidence=.9,
                    bbox=bbox) for i, label, bbox in [(4, 'person', [0, 0, .4, 1]), (8, 'horse', [.4, 0, 1, 1])]]
    entry = dict(mode='object_only', objects=objects, relations=[])
    regions = [dict(roi=i, label=o['label'], bbox=o['bbox']) for i, o in enumerate(objects)]
    native = dict(coco_id=1, filename='x.jpg', roi_count=2, **join_entry(entry, regions))
    return entry, regions, native


class Checks(unittest.TestCase):
    def test_one_to_one_not_many_GT_per_prediction(self):
        gt = [dict(id=i, label='person', bbox=[0, 0, .6, 1]) for i in (1, 2)]
        self.assertEqual(len(d.instance_matches(gt, [dict(label='person', bbox=[0, 0, .6, 1])])), 1)
        self.assertEqual(d.instance_matches(gt, [dict(label='horse', bbox=[0, 0, .6, 1])]), {})

    def test_augmenting_path_reaches_maximum_instead_of_greedy(self):
        gt = [dict(id=1, label='person', bbox=[0, 0, .6, 1]), dict(id=2, label='person', bbox=[.19, 0, .79, 1])]
        pred = [dict(label='person', bbox=[0, 0, .6, 1]), dict(label='person', bbox=[0, 0, .4, 1])]
        self.assertEqual(len(d.instance_matches(gt, pred)), 2)

    def test_selected_UPT_trace_rejection_collision_cap_and_native_guard(self):
        entry, regions, native = fixture()
        self.assertEqual([r['reason'] for r in d.replay(entry, regions, native)], ['kept', 'kept'])
        for label, bbox, expected in [('dog', [0, 0, .4, 1], 'no_same_class_YOLO'),
                                      ('person', [.8, 0, 1, 1], 'class_match_but_IoU_below_0.5')]:
            e = deepcopy(entry); e['objects'][0].update(label=label, bbox=bbox)
            n = dict(native, **join_entry(e, regions))
            self.assertEqual(d.replay(e, regions, n)[0]['reason'], expected)
        e = deepcopy(entry); e['objects'].append(dict(e['objects'][0], index=7, instance_id='different'))
        self.assertEqual(sum(t['reason'] == 'ROI_collision' for t in d.replay(e, regions, dict(native, **join_entry(e, regions)))), 2)
        rs = regions + [dict(regions[0], roi=2)]
        self.assertEqual(d.replay(entry, rs, dict(native, roi_count=3, **join_entry(entry, rs)))[0]['reason'], 'ambiguous_maximum_IoU')
        e = dict(mode='object_only', objects=[dict(index=i, instance_id=str(i), label='person', confidence=.9,
                 bbox=[i / 10, 0, (i + .8) / 10, 1]) for i in range(9)], relations=[])
        rs = [dict(roi=i, label='person', bbox=o['bbox']) for i, o in enumerate(e['objects'])]
        n = dict(native, roi_count=9, **join_entry(e, rs))
        self.assertEqual(d.replay(e, rs, n)[-1]['reason'], 'object_slot_cap')
        bad = deepcopy(native); bad['objects'][0]['instance_id'] = 'corrupt'
        with self.assertRaises(ValueError):
            d.replay(entry, regions, bad)

    def test_YOLO_float32_clip_order_and_top150(self):
        raw = [dict(label='horse', conf=.5, bbox=[-1, 0, 10, 10]), dict(label='person', conf=.9, bbox=[0, 0, 4, 10])]
        regions = d.yolo_regions(raw, 10, 10)
        self.assertEqual([r['label'] for r in regions], ['person', 'horse'])
        self.assertEqual(regions[1]['bbox'], [0, 0, 1, 1])
        self.assertEqual(len(d.yolo_regions(raw * 100, 10, 10)), 150)
        self.assertEqual(d.yolo_regions([], 10, 10), [])

    def test_caption_diagnostics_never_change_prompt_trace_or_matches(self):
        entry, _, native = fixture()
        detected = [dict(label=o['label'], conf=.9, bbox=[o['bbox'][0] * 100, 0, o['bbox'][2] * 100, 100]) for o in entry['objects']]
        categories = [dict(id=1, name='person'), dict(id=2, name='horse')]
        annotations = [dict(id=i, category_id=i, bbox=b, iscrowd=0) for i, b in [(1, [0, 0, 40, 100]), (2, [40, 0, 60, 100])]]
        args = native, entry, detected, dict(width=100, height=100), annotations
        a = d.image_coverage(*args, [dict(raw='two men', tokens=['two', 'men'])], categories)
        b = d.image_coverage(*args, [dict(raw='a horse', tokens=['a', 'horse'])], categories)
        self.assertEqual(a['trace'], b['trace']); self.assertEqual(a['stages'], b['stages']); self.assertEqual(a['gt_instances'], b['gt_instances'])
        self.assertNotEqual([c['caption_mentioned'] for c in a['classes']], [c['caption_mentioned'] for c in b['classes']])
        summary, missing = d.summarize([a])
        self.assertEqual(summary['stages']['native_M3_ROI']['matched_GT_instances'], 2)
        self.assertEqual(missing, [])

    def test_lexicon_longest_match_and_GT_exclusions(self):
        categories = [dict(id=1, name='person'), dict(id=2, name='teddy bear'), dict(id=3, name='bear'), dict(id=4, name='bicycle')]
        words = list(d.mentions(['women', 'with', 'teddy', 'bears', 'and', 'bikes'], d.noun_lexicon(categories)))
        self.assertEqual([m['category_id'] for m in words], [1, 2, 4])
        gt, excluded = d.gt_instances([dict(id=1, category_id=1, iscrowd=1, bbox=[0, 0, 1, 1]),
                                      dict(id=2, category_id=1, iscrowd=0, bbox=[0, 0, 0, 1])], {1: 'person'}, 10, 10)
        self.assertEqual(gt, []); self.assertEqual(excluded, {'crowd': 1, 'invalid_bbox': 1})

    def test_streaming_wrapper_basename_duplicates_and_SHA_with_mock_parser(self):
        def parse(stream):
            value = json.load(stream)
            yield '', 'start_map', None
            for key in value:
                yield '', 'map_key', key
        def kvitems(stream, prefix, **kwargs):
            value = json.load(stream)
            yield from (value['data'] if prefix == 'data' else value).items()
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, ijson=SimpleNamespace(parse=parse, kvitems=kvitems)):
            path = Path(tmp) / 'data.json'
            for payload in [{'x.jpg': {}}, {'data': {'/dir/x.jpg': {}}}, {'metadata': {}, 'data': {'x.jpg': {}}}]:
                path.write_text(json.dumps(payload)); expected = hashlib.sha256(path.read_bytes()).hexdigest()
                self.assertEqual(d.selected_mapping(path, {'x.jpg'}, expected), {'x.jpg': {}})
            with self.assertRaises(ValueError):
                d.selected_mapping(path, {'x.jpg'}, 'wrong')
            path.write_text(json.dumps({'a/x.jpg': {}, 'b/x.jpg': {}}))
            with self.assertRaises(ValueError):
                d.selected_mapping(path, {'x.jpg'}, hashlib.sha256(path.read_bytes()).hexdigest())

    def test_notebook_embedded_closure_hashes_symbols_and_no_neural_imports(self):
        if not (HERE / 'NATIVE_PROMPT_OBJECT_COVERAGE_CPU.ipynb').is_file():
            self.skipTest('Host notebook-packaging check; runtime source hashes already verified by runner')
        nb = json.loads((HERE / 'NATIVE_PROMPT_OBJECT_COVERAGE_CPU.ipynb').read_text(encoding='utf-8'))
        values = {}
        code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')
        for node in ast.parse(code).body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                try:
                    values[node.targets[0].id] = ast.literal_eval(node.value)
                except (ValueError, TypeError):
                    pass
        payload = values['SOURCE_PAYLOADS']
        for name, source in payload.items():
            self.assertEqual(hashlib.sha256(source.encode()).hexdigest(), values['SOURCE_SHA256'][name])
            if name.endswith('.py'):
                tree = ast.parse(source)
                for node in ast.walk(tree):
                    modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ''] if isinstance(node, ast.ImportFrom) else []
                    self.assertFalse(any(m.split('.')[0] in {'torch', 'transformers', 'kaggle', 'kaggle_secrets', 'pycocoevalcap'} for m in modules))
                compile(source, name, 'exec')
        for cell in nb['cells']:
            if cell['cell_type'] == 'code':
                compile(''.join(cell['source']), 'cell', 'exec')
                self.assertIsNone(cell['execution_count']); self.assertEqual(cell['outputs'], [])
        symbols = symtable.symtable(code, 'nb', 'exec')
        defined = {s.get_name() for s in symbols.get_symbols() if s.is_assigned() or s.is_imported()}
        builtins = set(dir(__builtins__)) if not isinstance(__builtins__, dict) else set(__builtins__)
        for child in symbols.get_children():
            for symbol in child.get_symbols():
                if symbol.is_referenced() and symbol.is_global():
                    self.assertIn(symbol.get_name(), defined | builtins)
        for name in ('captioning/__init__.py', 'captioning/upt_prompts.py', 'captioning/selected_relation_prompts.py',
                     'captioning/supervised_relations.py', 'captioning/upt_action_text.py', 'prompt_adapter_data.py', 'COHORT_LOCK.json'):
            self.assertIn(name, payload)
        self.assertEqual(nb['metadata']['kaggle']['accelerator'], 'none')


if __name__ == '__main__':
    unittest.main(verbosity=2)
