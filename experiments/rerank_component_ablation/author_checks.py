"""Local stdlib/metadata/mock checks only. Never executes scorers, Java or a model."""
import ast
import base64
import copy
import contextlib
import gzip
import hashlib
import json
import io
from pathlib import Path
import sys
import tempfile
import unittest

HERE=Path(__file__).resolve().parent


def main():
    nb=json.loads((HERE/'FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU.ipynb').read_text(encoding='utf-8'))
    setup=''.join(nb['cells'][1]['source']);literals={}
    for n in ast.parse(setup).body:
        if isinstance(n,ast.Assign) and len(n.targets)==1 and isinstance(n.targets[0],ast.Name) and n.targets[0].id in ('SOURCES','SOURCE_SHA256','SNAPSHOT_B64','SNAPSHOT_SHA256','COMPRESSED_SHA256'):
            literals[n.targets[0].id]=ast.literal_eval(n.value)
    src=literals['SOURCES'];sha=lambda b:hashlib.sha256(b).hexdigest()
    packed=base64.b64decode(literals['SNAPSHOT_B64'],validate=True);raw=gzip.decompress(packed);data=json.loads(raw)
    assert sha(packed)==literals['COMPRESSED_SHA256'] and sha(raw)==literals['SNAPSHOT_SHA256']
    assert len(data['rows'])==5000 and sum(len(r['candidates']) for r in data['rows'])==25000
    assert not any('image_path' in r or 'ids' in c for r in data['rows'] for c in r['candidates'])
    for cell in nb['cells']:
        if cell['cell_type']=='code':compile(''.join(cell['source']),'notebook-cell','exec');assert not cell['outputs'] and cell['execution_count'] is None
    for name,code in src.items():
        assert sha(code.encode())==literals['SOURCE_SHA256'][name];compile(code,name,'exec')
        for node in ast.walk(ast.parse(code)):
            if isinstance(node,ast.Import):assert all(n.name.split('.')[0] not in ('torch','transformers','open_clip','kaggle') for n in node.names)
            if isinstance(node,ast.ImportFrom):assert (node.module or '').split('.')[0] not in ('torch','transformers','open_clip','kaggle')
    assert 'references' not in ast.get_source_segment(src['ablation_data.py'],next(n for n in ast.parse(src['ablation_data.py']).body if isinstance(n,ast.FunctionDef) and n.name=='select'))
    assert "phase('prepare',1200)" in ''.join(nb['cells'][3]['source'])
    assert "'--no-deps'" in ''.join(nb['cells'][3]['source']) and "finally:" in ''.join(nb['cells'][3]['source'])
    for name,h in data['input_files_sha256'].items():
        original=HERE.parent/'beam_scst_epoch2/run1_review_cache'/name
        assert sha(original.read_bytes())==h,name
    checks=[]
    with tempfile.TemporaryDirectory(prefix='ablation-author-') as temp:
        folder=Path(temp)
        for name,code in src.items():
            p=folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_text(code,encoding='utf-8')
        sys.path.insert(0,temp)
        import ablation_data as d
        import score_ablation as s
        import test_ablation
        suite=unittest.TextTestRunner(verbosity=2).run(unittest.defaultTestLoader.loadTestsFromModule(test_ablation))
        assert suite.wasSuccessful()
        # Mock phase completion only: no actual metric is computed or published here.
        out=folder/'mock';out.mkdir();source=out/'snapshot.json';d.save(source,data)
        for p in d.POLICIES:
            d.save(out/(p+'_captions.json'),[dict(coco_id=r['coco_id'],caption=r['expected_D' if p!='DCO' else 'expected_DCO']) for r in data['rows']])
        d.save(out/'references.json',data['references'])
        names=['references.json']+[p+'_captions.json' for p in d.POLICIES]
        receipt=dict(snapshot_sha256=d.sha(source),images=5000,source_version=d.VERSION,checkpoint_sha256=d.CHECKPOINT,files_sha256={n:d.sha(out/n) for n in names})
        d.save(out/'selection_receipt.json',receipt)
        for name in ('references_ptb.json','D_ptb.json','DC_ptb.json','DCO_ptb.json'):d.save(out/name,dict(mock_only=True))
        seals={p.name:d.sha(p) for p in out.glob('*_ptb.json')};d.save(out/'tokenization_receipt.json',dict(files_sha256=seals))
        replay=dict(passed=True,expected_files=data['historical_environment']['evaluator_files'],chair_sha256=s.CHAIR_SHA)
        d.save(out/'evaluator_replay_receipt.json',replay);d.save(out/'smoke.json',dict(passed=True))
        for p in d.POLICIES:
            m=data['historical_metrics'][p] if p!='DC' else {k:.1 for k in d.METRICS}
            for phase,keys in [('basic',('BLEU_1','BLEU_4','CIDEr','ROUGE_L')),('chair',('CHAIRs','CHAIRi'))]+([('meteor',('METEOR',)),('spice',('SPICE',))] if p=='DC' else []):
                d.save(out/(p+'_'+phase+'.json'),dict(images=5000,metrics={k:m[k] for k in keys},input_sha256=seals))
        originals={p.name:p.read_bytes() for p in out.glob('*.json')}
        with contextlib.redirect_stdout(io.StringIO()):s.combine(out,source)
        assert set(d.read(out/'result.json')['metrics']['DC'])==set(d.METRICS)
        for bad in ('missing_spice','missing_metric','wrong_control','changed_caption','changed_tokens','wrong_evaluator'):
            for name,content in originals.items():(out/name).write_bytes(content)
            if bad=='missing_spice':(out/'DC_spice.json').unlink()
            elif bad=='missing_metric':
                value=d.read(out/'DC_basic.json');del value['metrics']['CIDEr'];d.save(out/'DC_basic.json',value)
            elif bad=='wrong_control':
                value=d.read(out/'D_basic.json');value['metrics']['CIDEr']+=.01;d.save(out/'D_basic.json',value)
            elif bad=='changed_caption':d.save(out/'DC_captions.json',[])
            elif bad=='changed_tokens':d.save(out/'DC_ptb.json',dict(changed=True))
            else:d.save(out/'evaluator_replay_receipt.json',dict(replay,passed=False))
            try:s.combine(out,source)
            except (ValueError,FileNotFoundError):checks.append(bad)
            else:raise AssertionError('Accepted '+bad)
        assert len(checks)==6
    assert 'torch' not in sys.modules and 'pycocoevalcap' not in sys.modules
    report=dict(status='AUTHOR_STATIC_METADATA_MOCK_PASS',date='2026-12-04',notebook_sha256=sha((HERE/'FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU.ipynb').read_bytes()),source_files=len(src),images=5000,candidates=25000,source_origin_files=len(data['input_files_sha256']),exact5000_historical_caption_controls='PASS in notebook builder',stdlib_tests=suite.testsRun,mock_combine_rejections=checks,checks=['Cells and embedded source compile; source/snapshot gzip/SHA integrity','Cached input origin SHA match; no images/checkpoint/token ids embedded','Reference-blind selector; fixed policy ratio and deterministic ties','Complete eight metrics or fail; missing/corrupted phases rejected','Historical controls/evaluator/tokenized-source guard; review preservation'],models_executed=False,scorers_executed=False,Java_executed=False,Kaggle_executed=False,limits=['Actual CPU dependency install, Java/metric smoke and eight metric values pending user run.'])
    (HERE/'AUTHOR_CHECKS.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print('AUTHOR_CHECKS PASS; no scorer/Java/model/Kaggle executed')


if __name__=='__main__':main()
