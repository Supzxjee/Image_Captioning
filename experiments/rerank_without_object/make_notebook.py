"""Build a CPU-only CE D/DC replay and carry forward audited SCST results."""
import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OLD = ROOT / 'experiments/rerank_component_ablation'
CACHE = HERE / 'ce_v183_review_cache'


def read(path): return json.loads(path.read_text(encoding='utf-8'))
def digest(raw): return hashlib.sha256(raw).hexdigest()


def replace_once(text, before, after):
    if text.count(before) != 1: raise ValueError('Changed upstream source: ' + before[:80])
    return text.replace(before, after, 1)


def sources():
    spec = importlib.util.spec_from_file_location('prior_notebook_builder', OLD / 'make_notebook.py')
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    prior = module.payloads()
    result = {name: (HERE / name).read_text(encoding='utf-8') for name in ('ablation_data.py', 'test_ablation.py')}
    for name in ('cpu_common.py', 'saved_quality_data.py'): result[name] = prior[name]
    score = prior['score_ablation.py']
    score = score.replace('SCST2_RERANK_COMPONENT_ABLATION_COMPLETE', 'CE_DC_WITH_SCST_REUSE_COMPLETE')
    score = score.replace('Pinned CPU evaluator assets match original source202.', 'Pinned CPU evaluator assets match original CE source179.')
    score = replace_once(score, 'seed=43,SCST_epochs=2,', 'seed=43,SCST_epochs=0,')
    score = replace_once(score, 'weights=dict(D=[1,0,0],DC=[3/7,4/7,0],DCO=[.3,.4,.3])', 'weights=dict(D=[1,0],DC=[3/7,4/7])')
    extra = '''    summaries={};flags={}
    for policy in POLICIES:
        caps=read(out/(policy+'_captions.json'))
        raw=read(out/(policy+'_chair_output.json'))
        all_metrics,counts=chair_counts(raw,caps)
        summaries[policy]=dict(counts=counts,Recall=all_metrics['Recall'],mean_words=sum(len(r['caption'].split()) for r in caps)/5000)
        flags[policy]={r['image_id']:bool(r['mscoco_hallucinated_words']) for r in raw['sentences']}
    repairs=sum(flags['D'][i] and not flags['DC'][i] for i in flags['D'])
    new_flags=sum(not flags['D'][i] and flags['DC'][i] for i in flags['D'])
    result['CE_summary']=summaries
    result['CE_DC_minus_D']=dict(delta_x100={k:100*(points['DC'][k]-points['D'][k]) for k in METRICS},CHAIR_repairs=repairs,CHAIR_new_flags=new_flags)
    result['SCST_reused']=snapshot['SCST_reused']
    result['detector_used_in_selector']=False
    result['detector_still_used_upstream_M3']=True
    result['provenance']=dict(newly_scored='All8 CE DC metrics; CE D basic/CHAIR replay',reused='CE D METEOR/SPICE and audited SCST v223 D/DC metrics; no new SCST scorer execution')
    result['limits']=['D/DC use no detector input in selection; Full M3 candidates still depend on detector regions.','One seed43 lineage, with separate candidate pools per checkpoint.','Retrospective exposed TEST; fixed D:C=3:4, no weight tuning.','CHAIR measures COCO object classes, not attributes/actions/relations.']
    save(out/'result.json',result)
    with (out/'comparison_ce_scst_x100.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['stage','policy',*METRICS]);writer.writeheader()
        for stage,groups in [('CE',points),('SCST2_reused_v223',snapshot['SCST_reused']['metrics'])]:
            for policy,metrics in groups.items():writer.writerow(dict(stage=stage,policy=policy,**{k:metrics[k]*100 for k in METRICS}))'''
    score = replace_once(score, "    save(out/'result.json',result)", extra)
    result['score_ablation.py'] = score
    for name, code in result.items(): ast.parse(code, filename=name)
    return result


def snapshot():
    from ablation_data import CHECKPOINT, VERSION, validate, select
    inventory = read(CACHE / 'ZIP_INVENTORY.json')
    if inventory['zip_sha256'] != '18347c68af4083bcf939372abfd0d167d6c4f2ed10caa8f44f56b8d3f289649d': raise ValueError('Wrong CE ZIP')
    for item in inventory['files']:
        if digest((CACHE / item['name']).read_bytes()) != item['sha256']: raise ValueError('Changed CE cache: ' + item['name'])
    origins = {}
    def loaded(path):
        raw = path.read_bytes(); origins[str(path.relative_to(ROOT))] = digest(raw)
        return json.loads(raw)
    beams = {}; clips = {}
    for rank in (0, 1):
        file = CACHE / f'beams_rank{rank}.json'; worker = loaded(CACHE / f'worker{rank}.json')
        if not worker['complete'] or worker['checkpoint_sha256'] != CHECKPOINT or digest(file.read_bytes()) != worker['beams_sha256']: raise ValueError('CE beam receipt failed')
        records = loaded(file)
        if len(records) != 2500: raise ValueError('Incomplete CE beam shard')
        for row in records:
            if row['coco_id'] in beams: raise ValueError('Duplicate CE beam ID')
            beams[row['coco_id']] = row
        file = CACHE / f'rerank/scores_rank{rank}.jsonl'; worker = loaded(CACHE / f'rerank/worker{rank}.json')
        raw = file.read_bytes(); origins[str(file.relative_to(ROOT))] = digest(raw)
        if not worker['complete'] or worker['images'] != 2500 or worker['scored_pairs'] != 12500 or digest(raw) != worker['scores_sha256']: raise ValueError('CE CLIP receipt failed')
        for line in raw.decode().splitlines():
            row = json.loads(line)
            if row['coco_id'] in clips: raise ValueError('Duplicate CE CLIP ID')
            clips[row['coco_id']] = row
    historical = loaded(CACHE / 'rerank/result.json')
    if historical['checkpoint_sha256'] != CHECKPOINT or historical['checkpoint_source'] != VERSION: raise ValueError('Wrong CE result lineage')
    expected = {r['coco_id']: r['caption'] for r in loaded(CACHE / 'rerank/decoder_rank0_captions.json')}
    refs = loaded(CACHE / 'test_references.json')
    locked = read(ROOT / 'experiments/clip_patch_baseline/TEST199_LOCK.json')['expected_test_ids']
    if sorted(beams) != locked or set(beams) != set(clips) or set(beams) != set(expected): raise ValueError('Wrong CE TEST cohort')
    if digest((CACHE / 'test_references.json').read_bytes()) != '311ff29fc3dab1dde650a01b141c2498fbc44a4d7f96f63059dfffe0bdd6e776': raise ValueError('Changed TEST reference bytes')
    rows = [dict(coco_id=i, candidates=[dict(caption=c['caption'], logprob=c['logprob']) for c in beams[i]['candidates']],
                 clipscore=clips[i]['clipscore'], expected_D=expected[i]) for i in locked]
    scst = loaded(OLD / 'RESULT_V223.json')
    if scst['status'] != 'RERANK_COMPONENT_ABLATION_COMPLETE_AUDITED' or scst['seed'] != 43 or scst['SCST_epochs'] != 2: raise ValueError('Wrong reused SCST audit')
    scst_subset = dict(output_version=scst['output_version'], checkpoint_source=scst['checkpoint_source'],
                       checkpoint_sha256=scst['checkpoint_sha256'], seed=43, SCST_epochs=2,
                       metrics={p: scst['metrics'][p] for p in ('D', 'DC')},
                       counts={p: scst['counts'][p] for p in ('D', 'DC')},
                       comparison=scst['comparisons']['DC-minus-D'], provenance='Reused audited v223; not newly scored')
    data = dict(source_version=VERSION, checkpoint_sha256=CHECKPOINT, seed=43, SCST_epochs=0, CE_epoch=8,
                candidate_output='ducanh3/notebook7bc83c4c76/183', rows=rows, references=refs,
                historical_metrics={'D': historical['metrics']['decoder_rank0']}, historical_environment=loaded(CACHE / 'environment.json'),
                SCST_reused=scst_subset, input_files_sha256=origins)
    validate(data)
    if 'detected' in json.dumps(rows) or any(set(r) != {'coco_id', 'candidates', 'clipscore', 'expected_D'} for r in rows): raise ValueError('Detector data accidentally packaged')
    raw = json.dumps(data, ensure_ascii=False, separators=(',', ':'), allow_nan=False).encode()
    packed = gzip.compress(raw, mtime=0)
    target = HERE / 'ce179_dc_snapshot.json.gz'; target.write_bytes(packed)
    manifest = dict(source_version=VERSION, checkpoint_sha256=CHECKPOINT, candidate_output=data['candidate_output'],
                    compressed_bytes=len(packed), compressed_sha256=digest(packed), snapshot_sha256=digest(raw),
                    SCST_reused_source=scst_subset['output_version'], input_files_sha256=origins,
                    images=5000, candidates=25000, DC_selected_rank_histogram={str(i): sum(select(r, 'DC')[0] == i for r in rows) for i in range(5)},
                    source_sha256={n: digest(c.encode()) for n, c in sources().items()}, metrics_run_locally=False, models_run_locally=False)
    (HERE / 'BUILD_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    print('Snapshot prepared; exact CE D top1 replay and source checks PASS. No metric execution.', len(packed), flush=True)
    return data, manifest


def build(commit):
    data, manifest = snapshot(); src = sources()
    old = read(OLD / 'FULL_SCST2_RERANK_COMPONENT_ABLATION_CPU_V2.ipynb')
    setup = ''.join(old['cells'][1]['source'])
    setup = setup[:setup.index('SOURCES=')]
    setup = setup.replace('full_scst2_rerank_components_cpu_v2', 'ce179_dc_with_scst223_cpu')
    setup = setup.replace('fixed source202', 'CE179 candidates183; reuse SCST223')
    url = f'https://raw.githubusercontent.com/Supzxjee/Image_Captioning/{commit}/experiments/rerank_without_object/ce179_dc_snapshot.json.gz'
    constants = dict(SOURCES=src, SOURCE_SHA256=manifest['source_sha256'], SNAPSHOT_URL=url,
                     SNAPSHOT_COMPRESSED_BYTES=manifest['compressed_bytes'], SNAPSHOT_SHA256=manifest['snapshot_sha256'], COMPRESSED_SHA256=manifest['compressed_sha256'])
    setup += ''.join(key + '=' + repr(value) + '\n' for key, value in constants.items())
    helper = ''.join(old['cells'][2]['source'])
    execute = ''.join(old['cells'][3]['source']).replace('SCST2_RERANK_COMPONENT_ABLATION_COMPLETE', 'CE_DC_WITH_SCST_REUSE_COMPLETE')
    header = '''# CE D+C rerank + reuse SCST v223 — CPU only

Chọn Accelerator=None, Internet ON. Không cần Dataset, Secret, checkpoint, ảnh hoặc GPU. Không chạy lại captioner, CLIP, YOLO hay SCST.

CE Full seed43 checkpoint v179 best epoch8; dùng đúng 25.000 ứng viên/CLIP scores đã lưu ở v183. So D và D+C (tỷ lệ 3:4, O=0). Snapshot chọn câu không chứa detection/ROI hoặc điểm O; references chỉ phục vụ evaluator. Không đổi normalization, tie hoặc tune theo TEST.

SCST cùng lineage v202 đã được chấm D/DC ở v223: tái sử dụng kết quả đã audit, ghi rõ provenance. Notebook chỉ chấm mới CE DC đủ8metric, replay CE D basic+CHAIR; CE D METEOR/SPICE reuse sau source/caption/evaluator checks. Cuối lượt xuất cả CE và SCST cùng nguồn.

Full M3 vẫn dùng detector/ROI khi sinh ứng viên: chỉ rerank D+C không dùng YOLO, không gọi toàn hệ thống detector-free. TEST đã từng được quan sát, đây là phân tích hồi cứu. Theo dõi cả CIDEr, CHAIR, độ dài, recall, repairs/new flags; báo cáo kết quả kể cả không cải thiện.

WALL_HOURS=4 là giới hạn dừng CPU, không ETA. Mỗi30giây có heartbeat. Nếu lỗi giữ toàn bộ Output và gửi reviewZIP; không chạy lại tự động. Trợ lý chỉ kiểm stdlib/mock/AST, chưa chạy scorer/model/Kaggle.
'''
    cells = []
    for i, (kind, code) in enumerate([('markdown', header), ('code', setup), ('code', helper), ('code', execute)]):
        if kind == 'code': ast.parse(code)
        cell = dict(cell_type=kind, id=f'ce-dc-{i}', metadata={}, source=code.splitlines(keepends=True))
        if kind == 'code': cell.update(outputs=[], execution_count=None)
        cells.append(cell)
    nb = dict(nbformat=4, nbformat_minor=5, metadata=old['metadata'], cells=cells)
    target = HERE / 'CE179_DC_RERANK_WITH_SCST223_COMPARISON_CPU.ipynb'
    target.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
    kernel = sum(len(''.join(c['source']).encode()) for c in cells)
    assert len(commit) == 40 and all(c in '0123456789abcdef' for c in commit)
    assert target.stat().st_size < 1000000 and kernel < 1000000
    manifest.update(asset_commit=commit, snapshot_url=url, notebook_bytes=target.stat().st_size,
                    kernel_bytes=kernel, notebook_sha256=digest(target.read_bytes()))
    (HERE / 'BUILD_MANIFEST.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
    return target


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--asset-commit')
    args = parser.parse_args()
    if args.asset_commit: print(build(args.asset_commit).name)
    else: snapshot()
