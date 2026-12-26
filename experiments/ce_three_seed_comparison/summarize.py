"""Combine audited CE runs using saved metadata only; no model/scorer imports."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import statistics

P = Path(__file__).resolve().parent
R = P.parents[1]
SEEDS = [42, 43, 44]
METRICS = ['BLEU_1', 'BLEU_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'CHAIRs', 'CHAIRi', 'Recall']
POLICIES = ['decoder_rank0', 'clip_object_fixed']
read = lambda p: json.loads(Path(p).read_bytes())
paths = {
    ('Baseline', 42): 'experiments/baseline_ce_rerank/RESULT.json',
    ('Baseline', 43): 'experiments/baseline_multiseed_rerank/seed43/RESULT.json',
    ('Baseline', 44): 'experiments/baseline_multiseed_rerank/seed44/RESULT.json',
    ('M1+M2', 42): 'experiments/m2_ce_rerank/RESULT.json',
    ('M1+M2', 43): 'experiments/m2_seed43_test_rerank/RESULT.json',
    ('M1+M2', 44): 'experiments/m2_seed44_test_rerank/RESULT.json',
}
results = {key:read(R / path) for key,path in paths.items()}
cache43 = read(R / '.git/baseline_ce43_rr_v2_review_cache.json')['text']
cache44 = read(R / '.git/baseline_ce44_rr_review_cache.json')['text']
roots = {
    ('Baseline', 42): R / '.git/baseline_ce42_rr_review/TEST',
    ('M1+M2', 42): R / '.git/m2ce245/TEST',
    ('M1+M2', 43): R / '.git/m2_ce43_test_rr_success',
    ('M1+M2', 44): R / '.git/m2_ce44_test_rr_v2',
}


def saved(key, name):
    if key == ('Baseline', 43):
        return json.loads(cache43[name])
    if key == ('Baseline', 44):
        return json.loads(cache44[name])
    return read(roots[key] / name)


checks = 0


def check(value):
    global checks
    assert value, 'Comparison check ' + str(checks + 1)
    checks += 1


reference_key = ('Baseline', 42)
refs = saved(reference_key, 'test_references.json')
vocab = saved(reference_key, 'vocabulary.json')
env = saved(reference_key, 'environment.json')
clip = saved(reference_key, 'rerank/clip_assets.json')
test_lock = saved(reference_key, 'test_lock.json')
inputs = lambda key:[(x['coco_id'], x['image_sha256'], x['detected'])
                    for x in saved(key, 'rerank/inference_inputs.json')]
original_inputs = inputs(reference_key)
gt = {x['image_id']:set(x['mscoco_gt_words']) for x in
      saved(reference_key, 'rerank/decoder_rank0_chair_output.json')['sentences']}
for key,result in results.items():
    check(result['seed'] == key[1] and result['images'] == 5000 and result['training'] is False)
    check(result['selector'] == results[reference_key]['selector'])
    check(saved(key, 'test_references.json') == saved(key, 'rerank/test_references.json') == refs)
    check(saved(key, 'vocabulary.json') == vocab and len(vocab) == 10000)
    current_env = saved(key, 'environment.json')
    for field in ['pycocoevalcap', 'java_archive_sha256', 'corenlp_archive_sha256', 'evaluator_files']:
        check(current_env[field] == env[field])
    current_clip = saved(key, 'rerank/clip_assets.json')
    for field in ['id', 'revision', 'files_sha256']:
        check(current_clip[field] == clip[field])
    check(inputs(key) == original_inputs)
    lock = saved(key, 'test_lock.json')
    for field in ['expected_test_ids', 'test_id_sha256', 'beam_width', 'max_new_tokens', 'length_normalization']:
        check(lock[field] == test_lock[field])
    for policy in POLICIES:
        sentences = saved(key, f'rerank/{policy}_chair_output.json')['sentences']
        check(len(sentences) == 5000 and {x['image_id']:set(x['mscoco_gt_words']) for x in sentences} == gt)
        check(result['metrics'][policy]['counts']['reference_unique'] == 15746)
check(len({x['checkpoint_sha256'] for x in results.values()}) == 6)
summary = {}
for model in ['Baseline', 'M1+M2']:
    for policy in POLICIES:
        label = model + (' + rerank' if policy == 'clip_object_fixed' else '')
        summary[label] = {}
        for metric in METRICS:
            values = [100 * results[model,seed]['metrics'][policy][metric] for seed in SEEDS]
            summary[label][metric] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values), values=values)
prior_summary = read(R / 'experiments/m2_three_seed_summary/RESULT.json')['summary']
for label,policy in [('M1+M2', 'decoder_rank0'), ('M1+M2 + rerank', 'clip_object_fixed')]:
    for metric in METRICS:
        check(abs(summary[label][metric]['mean'] - prior_summary[policy][metric]['mean']) < 1e-12)
        check(abs(summary[label][metric]['sample_std'] - prior_summary[policy][metric]['sample_std']) < 1e-12)
comparisons = {
    'Baseline rerank - top1': [('Baseline', 'clip_object_fixed'), ('Baseline', 'decoder_rank0')],
    'M1+M2 rerank - top1': [('M1+M2', 'clip_object_fixed'), ('M1+M2', 'decoder_rank0')],
    'M1+M2 - Baseline, top1': [('M1+M2', 'decoder_rank0'), ('Baseline', 'decoder_rank0')],
    'M1+M2 - Baseline, rerank': [('M1+M2', 'clip_object_fixed'), ('Baseline', 'clip_object_fixed')],
}
deltas = {}
for label,((a,pa),(b,pb)) in comparisons.items():
    deltas[label] = {}
    for metric in METRICS:
        values = [100 * (results[a,s]['metrics'][pa][metric] - results[b,s]['metrics'][pb][metric]) for s in SEEDS]
        deltas[label][metric] = dict(mean=statistics.mean(values), sample_std=statistics.stdev(values), values=values)
report = dict(seeds=SEEDS, split='Karpathy TEST5000', n_runs_per_configuration=3, sample_SD_ddof=1,
              summary=summary, paired_seed_deltas=deltas,
              checks=dict(passed=True, assertions=checks, same_references_vocab_scorer_CLIP_images_detector_GT_beam_selector=True,
                          published_M2_means_and_SD_unchanged=True, local_model_or_scorer_executed=False),
              provenance=[dict(model=key[0], seed=key[1], result_file=path,
                               result_file_sha256=hashlib.sha256((R / path).read_bytes()).hexdigest(),
                               checkpoint_sha256=results[key]['checkpoint_sha256'], CE_best_epoch=results[key]['CE_epoch'],
                               evaluation_version=results[key].get('evaluation_version'), zip_sha256=results[key]['zip_sha256'])
                          for key,path in paths.items()],
              caveats=['SD describes three runs, not an image confidence interval; same 5000 images reused, not 15000 independent images.',
                       'No significance or equivalence claim follows from n=3 seed means/SD.',
                       'CE43 trained Torch2.11.0+cu130 and evaluated cu128; strict weights and GPU beam checks passed in user artifacts; bitwise cross-build equivalence not established.',
                       'CE44 full training ZIP/latest/binaries not independently reviewed; CE10 binding and TEST artifacts audited.',
                       'TEST previously exposed in development; detector and CHAIR limitations remain.'])
(P / 'RESULT.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
with (P / 'ALL_SEEDS_TEST.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['model', 'seed', 'policy'] + METRICS)
    writer.writeheader()
    for (model,seed),result in results.items():
        for policy in POLICIES:
            writer.writerow(dict(model=model, seed=seed, policy=policy, **{k:100*result['metrics'][policy][k] for k in METRICS}))
with (P / 'MEAN_STD_TEST.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['metric'] + [label + suffix for label in summary for suffix in ['_mean', '_sample_std']])
    for metric in METRICS:
        writer.writerow([metric] + [summary[label][metric][field] for label in summary for field in ['mean', 'sample_std']])
with (P / 'PAIRED_SEED_DELTAS.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['comparison', 'metric', 'seed42', 'seed43', 'seed44', 'mean', 'sample_std'])
    for comparison,metrics in deltas.items():
        for metric,value in metrics.items():
            writer.writerow([comparison, metric] + value['values'] + [value['mean'], value['sample_std']])
labels = dict(BLEU_1='BLEU-1', BLEU_4='BLEU-4', METEOR='METEOR', ROUGE_L='ROUGE-L', CIDEr='CIDEr',
              SPICE='SPICE', CHAIRs='CHAIRs (%)', CHAIRi='CHAIRi (%)', Recall='Object recall (%)')
lines = ['# Baseline và M1+M2 sau CE — ba seed42/43/44, TEST top1 và rerank', '',
         'Đủ3seed cho cả bốn cấu hình. Các điểm chất lượng nhân100; CHAIR/recall theo %. Mean và sampleSD(ddof1,n3) tính từ giá trị chưa làm tròn. Không chạy lại mô hình/scorer/Kaggle local.', '',
         '| Độ đo | Baseline | Baseline + rerank | M1+M2 | M1+M2 + rerank |', '|---|---:|---:|---:|---:|']
for metric in METRICS:
    lines.append('| ' + labels[metric] + ' | ' + ' | '.join(
        f"{v[metric]['mean']:.2f} ± {v[metric]['sample_std']:.2f}" for v in summary.values()) + ' |')
lines += ['', '| Seed | Baseline CIDEr | CHAIRs% | Baseline+RR CIDEr | CHAIRs% |', '|---|---:|---:|---:|---:|']
for seed in SEEDS:
    a,b = [results['Baseline',seed]['metrics'][p] for p in POLICIES]
    lines.append(f"| {seed} | {100*a['CIDEr']:.4f} | {100*a['CHAIRs']:.2f} | {100*b['CIDEr']:.4f} | {100*b['CHAIRs']:.2f} |")
lines += ['', '## Kết luận trong phạm vi bằng chứng', '',
          'Rerank tăng CIDEr, giảm CHAIRs/CHAIRi và tăng recall ở cả ba seed của cả hai mô hình. Baseline BLEU-4 giảm ở42/43 nhưng tăng ở44; M1+M2 BLEU-4 giảm cả3seed. Không nói rerank cải thiện mọi độ đo.', '']
for comparison in ['M1+M2 - Baseline, top1', 'M1+M2 - Baseline, rerank']:
    d = deltas[comparison]
    lines.append(f"- {comparison}: mean ΔCIDEr {d['CIDEr']['mean']:+.4f}, ΔCHAIRs {d['CHAIRs']['mean']:+.4f} điểm phần trăm; CIDEr cao hơn/CHAIRs thấp hơn ở từng seed. Đây là thống kê mô tả, không tự suy ra ý nghĩa thống kê.")
lines += ['', 'Tách lợi ích kiến trúc khỏi lợi ích rerank bằng matched-seed/matched-policy. Không quy toàn bộ gain từ Baseline top1 tới M1+M2+rerank cho kiến trúc.', '',
          '## Nguồn và giới hạn', '',
          '- Source JSON và SHA từng lượt nằm trong RESULT.json; Baseline43 TEST user xác nhận ducanh2403/2-vi-cai-kia-qua-nhieu/v292, CE43 nguồn v3/best8. Baseline44 outputv260/best7. Baseline42 outputv281/CEv188best9.',
          '- Đã đối chiếu references/vocab/scorer digests/Java archives/CLIP assets/image SHA/detector rows/GT objects/beam/selector giữa6lượt. M2 mean/SD khớp nguyên bảng đã audit trước. Binary weights không được load/hash trên host.',
          '- SD giữa3seed không phải CI theoảnh. Không gộp thành15.000ảnh độc lập, không claim significance/equivalence hoặc novelty từ bảng này. TEST lịch sử đã tiếp xúc trong phát triển.',
          '- CE43: trainingcu130/inferencecu128 của cùng publicTorch2.11.0; user-run strictweights/GPUbeamchecks PASS, bitwise equivalence chưa xác lập. CE44: chưa có ZIP train đầy đủ để audit độc lập latest/log/binary, chỉ CE10 binding+TEST.',
          '- NLL lịch sử thuộc captioner, không phải NLL của câu rerank; không đưa vào bảng9metrics. Giới hạn CHAIR/detector-overlap giữ nguyên. Không sửa manuscript hoặc trộn M3/SCST vào bảng CE này.', '']
(P / 'RESULT.md').write_text('\n'.join(lines), encoding='utf-8')
tex = ['% CE TEST5000, seeds42/43/44, sample SD(ddof1), all metrics x100', '\\begin{tabular}{lrrrr}', '\\hline',
       'Metric & Baseline & Baseline+RR & M1+M2 & M1+M2+RR \\\\', '\\hline']
for metric in METRICS:
    tex.append(labels[metric].replace('%', '\\%') + ' & ' + ' & '.join(
        f"${v[metric]['mean']:.2f} \\pm {v[metric]['sample_std']:.2f}$" for v in summary.values()) + ' \\\\')
tex += ['\\hline', '\\end{tabular}']
(P / 'TABLE.tex').write_text('\n'.join(tex), encoding='utf-8')
for name,target in [('RESULT.md','Ket_qua_CE_Baseline_M2_3_seed.md'), ('ALL_SEEDS_TEST.csv','CE_Baseline_M2_3_seed_chi_tiet.csv'),
                    ('MEAN_STD_TEST.csv','CE_Baseline_M2_3_seed_mean_SD.csv'), ('PAIRED_SEED_DELTAS.csv','CE_Baseline_M2_3_seed_doi_chieu.csv'),
                    ('TABLE.tex','Bang_CE_Baseline_M2_3_seed.tex')]:
    shutil.copy2(P / name, Path.home() / 'Downloads' / target)
print((P / 'RESULT.md').read_text(encoding='utf-8'))
print('METADATA_CHECKS', checks)
