"""Local source/input/completion mocks only; never executes metrics or neural code."""
import ast
import contextlib
import gzip
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import urllib.request
import urllib.error
from unittest.mock import patch
from make_notebook import sources, read, HERE


def main():
    src=sources();manifest=read(HERE/'BUILD_MANIFEST.json')
    packed=(HERE/'ce179_dc_snapshot.json.gz').read_bytes();raw=gzip.decompress(packed);data=json.loads(raw)
    assert hashlib.sha256(raw).hexdigest()==manifest['snapshot_sha256']
    assert hashlib.sha256(packed).hexdigest()==manifest['compressed_sha256']
    for code in src.values():ast.parse(code)
    selector=next(n for n in ast.parse(src['ablation_data.py']).body if isinstance(n,ast.FunctionDef) and n.name=='select')
    body=ast.get_source_segment(src['ablation_data.py'],selector)
    assert not any(word in body for word in ('detected','object_score','references','roi'))
    assert not any('captioning/' in name for name in src)
    for name,digest in data['input_files_sha256'].items():
        path=HERE.parents[1]/name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
    with tempfile.TemporaryDirectory() as temporary:
        folder=Path(temporary)
        for name,code in src.items():(folder/name).write_text(code,encoding='utf-8')
        sys.path.insert(0,temporary)
        try:
            import ablation_data as d
            import score_ablation as s
            out=folder/'mock';out.mkdir();source=out/'snapshot.json';d.save(source,data)
            with contextlib.redirect_stdout(io.StringIO()):d.prepare(source,out)
            for name in ('references_ptb.json','D_ptb.json','DC_ptb.json'):d.save(out/name,{'mock_only':True})
            seals={p.name:d.sha(p) for p in out.glob('*_ptb.json')}
            d.save(out/'tokenization_receipt.json',dict(files_sha256=seals))
            replay=dict(passed=True,expected_files=data['historical_environment']['evaluator_files'],chair_sha256=s.CHAIR_SHA)
            d.save(out/'evaluator_replay_receipt.json',replay);d.save(out/'smoke.json',dict(passed=True))
            for policy in d.POLICIES:
                point=data['historical_metrics']['D'] if policy=='D' else {k:.1 for k in d.METRICS}
                for mode,keys in [('basic',('BLEU_1','BLEU_4','CIDEr','ROUGE_L')),('chair',('CHAIRs','CHAIRi'))]+([('meteor',('METEOR',)),('spice',('SPICE',))] if policy=='DC' else []):
                    d.save(out/(policy+'_'+mode+'.json'),dict(images=5000,metrics={k:point[k] for k in keys},input_sha256=seals))
                # Synthetic completion fixture; no real CHAIR metric or labels computed.
                d.save(out/(policy+'_chair_output.json'),dict(sentences=[dict(image_id=r['coco_id'],mscoco_hallucinated_words=[]) for r in data['rows']]))
            originals={p.name:p.read_bytes() for p in out.glob('*.json')}
            counts=dict(images=5000,hallucinated_captions=0,hallucinated_mentions=0,object_mentions=1,recalled_unique=1,reference_unique=1)
            with patch.object(s,'chair_counts',return_value=({'Recall':1.},counts)),contextlib.redirect_stdout(io.StringIO()):s.combine(out,source)
            result=d.read(out/'result.json')
            assert result['status']=='CE_DC_WITH_SCST_REUSE_COMPLETE' and result['SCST_epochs']==0
            assert set(result['metrics'])=={'D','DC'} and result['SCST_reused']==data['SCST_reused']
            assert result['detector_used_in_selector'] is False
            checks=['complete_mock']
            for error in ('missing_spice','missing_metric','wrong_control','changed_caption','changed_tokens','wrong_evaluator'):
                for name,content in originals.items():(out/name).write_bytes(content)
                if error=='missing_spice':(out/'DC_spice.json').unlink()
                elif error=='missing_metric':
                    value=d.read(out/'DC_basic.json');del value['metrics']['CIDEr'];d.save(out/'DC_basic.json',value)
                elif error=='wrong_control':
                    value=d.read(out/'D_basic.json');value['metrics']['CIDEr']+=.01;d.save(out/'D_basic.json',value)
                elif error=='changed_caption':d.save(out/'DC_captions.json',[])
                elif error=='changed_tokens':d.save(out/'DC_ptb.json',{'changed':True})
                else:d.save(out/'evaluator_replay_receipt.json',dict(replay,passed=False))
                try:s.combine(out,source)
                except (ValueError,FileNotFoundError):checks.append(error)
                else:raise AssertionError('Accepted '+error)
        finally:sys.path.remove(temporary)
    assert 'torch' not in sys.modules and 'pycocoevalcap' not in sys.modules
    notebook=HERE/'CE179_DC_RERANK_WITH_SCST223_COMPARISON_CPU.ipynb'
    download_checks=[]
    if notebook.exists():
        nb=read(notebook);literal={}
        for cell in nb['cells']:
            if cell['cell_type']=='code':ast.parse(''.join(cell['source']));assert not cell['outputs'] and cell['execution_count'] is None
        for node in ast.parse(''.join(nb['cells'][1]['source'])).body:
            if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name) and node.targets[0].id in ('SOURCES','SOURCE_SHA256','SNAPSHOT_URL','SNAPSHOT_COMPRESSED_BYTES','SNAPSHOT_SHA256','COMPRESSED_SHA256'):
                literal[node.targets[0].id]=ast.literal_eval(node.value)
        assert literal['SOURCES']==src and literal['SOURCE_SHA256']==manifest['source_sha256']
        assert manifest['asset_commit'] in literal['SNAPSHOT_URL']
        assert notebook.stat().st_size<1000000 and sum(len(''.join(c['source']).encode()) for c in nb['cells'])<1000000
        function=next(n for n in ast.parse(''.join(nb['cells'][2]['source'])).body if isinstance(n,ast.FunctionDef) and n.name=='fetch_snapshot')
        scope=dict(urllib=urllib,gzip=gzip,hashlib=hashlib,**literal)
        exec(compile(ast.Module(body=[function],type_ignores=[]),'fetch-mock','exec'),scope)
        with contextlib.redirect_stdout(io.StringIO()):
            for mode in ('success','changed','truncated','oversized','wrong_raw','network'):
                scope['SNAPSHOT_SHA256']=literal['SNAPSHOT_SHA256'];content=packed
                if mode=='changed':content=bytes([packed[0]^1])+packed[1:]
                elif mode=='truncated':content=packed[:100]
                elif mode=='oversized':content=packed+b'x'
                elif mode=='wrong_raw':scope['SNAPSHOT_SHA256']='wrong'
                kwargs=dict(side_effect=urllib.error.URLError('mock')) if mode=='network' else dict(return_value=io.BytesIO(content))
                with patch('urllib.request.urlopen',**kwargs):
                    try:value=scope['fetch_snapshot']()
                    except (ValueError,urllib.error.URLError):assert mode!='success'
                    else:assert mode=='success' and value==raw
                download_checks.append(mode)
    report=dict(status='STATIC_METADATA_COMPLETION_MOCK_PASS',images=5000,candidates=25000,source_files=len(src),
                source_origin_hashes=len(data['input_files_sha256']),completion_mocks=checks,
                selector_unit_tests=7,download_mock_checks=download_checks,notebook_checked=notebook.exists(),
                models_executed=False,scorers_executed=False,Java_executed=False,Kaggle_executed=False)
    (HERE/'AUTHOR_CHECKS.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
    print('Author checks PASS: sources/hashes, seven completion mocks; no model/scorer execution.')


if __name__=='__main__':main()
