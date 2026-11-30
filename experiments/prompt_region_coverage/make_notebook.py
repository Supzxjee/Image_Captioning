"""Literal CPU notebook packaging only; never execute the real data audit."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
NAME = 'NATIVE_PROMPT_OBJECT_COVERAGE_CPU.ipynb'


def build():
    shared = HERE.parent / 'prompt_region_train_audit'
    csa = HERE.parent / 'csa_paper'
    paths = {name: HERE / name for name in ('coverage_data.py', 'run_coverage.py', 'test_coverage.py', 'COHORT_LOCK.json', 'PROTOCOL.md')}
    paths.update({name: shared / name for name in ('audit_data.py', 'coco_annotations.py', 'PROMPT175_LOCK.json')})
    paths.update({name: csa / name for name in ('prompt_adapter_data.py', 'grounding_labels.py')})
    for name in ('__init__.py', 'upt_prompts.py', 'selected_relation_prompts.py', 'supervised_relations.py', 'upt_action_text.py'):
        paths['captioning/' + name] = ROOT / 'captioning' / name
    payload = {name: path.read_text(encoding='utf-8') for name, path in paths.items()}
    hashes = {name: hashlib.sha256(text.encode()).hexdigest() for name, text in payload.items()}
    config = (shared / 'notebook_config.py').read_text(encoding='utf-8')
    config = config.replace("RUN_TAG='v1'", "UPT_CACHE=Path('/kaggle/input/datasets/ducanh2403/upt-prompts-full-all-actions-v2/prompt_cache.json')\nDETECTIONS=Path('/kaggle/input/datasets/ducanh2403/objectdetectionecache/objectdetectioncache.json')\nRUN_TAG='v1'")
    config = config.replace('native_prompt_region_train_audit_', 'native_prompt_object_coverage_')
    config = config.replace('for path in (PROMPT_ROOT,COCO_ROOT,COCO_JSON):', 'for path in (PROMPT_ROOT,COCO_ROOT,COCO_JSON,UPT_CACHE,DETECTIONS):')
    config = config.replace('annotation_source=ANNOTATION_SOURCE,wall_seconds=', 'upt_cache=str(UPT_CACHE),detections=str(DETECTIONS),annotation_source=ANNOTATION_SOURCE,wall_seconds=')
    config += '\nSOURCE_PAYLOADS=' + repr(payload) + '\nSOURCE_SHA256=' + repr(hashes) + '\n'
    previous = json.loads((shared / 'NATIVE_PROMPT_REGION_TRAIN_AUDIT_CPU.ipynb').read_text(encoding='utf-8'))
    helpers = ''.join(previous['cells'][2]['source']).replace('CPU prompt/region audit active;', 'CPU object coverage active;')
    runner = (shared / 'notebook_run.py').read_text(encoding='utf-8')
    runner = runner.replace('target.write_bytes(raw)', 'target.parent.mkdir(parents=True,exist_ok=True)\n            target.write_bytes(raw)')
    runner = runner.replace('from PIL import Image;', 'import numpy;')
    runner = runner.replace("    cfg['wall_seconds']=", "    phase='fixture_preflight'\n    run([sys.executable,'-u',SOURCE/'test_coverage.py'],120)\n    cfg['wall_seconds']=")
    runner = runner.replace("SOURCE/'run_audit.py'", "SOURCE/'run_coverage.py'")
    runner = runner.replace("complete=summary['metadata_complete'] and summary['review_images_complete']", "complete=summary['status']=='OBJECT_PROMPT_COVERAGE_COMPLETE' and summary['images']==200")
    runner = runner.replace('metadata_complete_review_images_partial', 'incomplete')
    texts = [('markdown', (HERE / 'NOTEBOOK_GUIDE.md').read_text(encoding='utf-8')), ('code', config), ('code', helpers), ('code', runner)]
    cells = []
    for kind, text in texts:
        cell = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
        if kind == 'code':
            compile(text, 'notebook cell', 'exec')
            cell.update(execution_count=None, outputs=[])
        cells.append(cell)
    nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=dict(kernelspec=dict(display_name='Python 3', language='python', name='python3'), language_info=dict(name='python'), kaggle=dict(accelerator='none', isInternetEnabled=True)))
    path = HERE / NAME
    path.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    (HERE / 'SOURCE_MANIFEST.json').write_text(json.dumps(dict(source_sha256=hashes, notebook_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), real_data_or_model_run=False, CPU_only=True), indent=2) + '\n', encoding='utf-8')
    print(NAME, len(payload), 'payloads; prepared, not run')


if __name__ == '__main__':
    build()
