"""Audit cached user-provided metadata and saved scores; never execute ZIP code."""
import ast
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics

P = Path(__file__).resolve().parent
R = P.parents[2]
cache = json.loads((R / '.git/baseline_ce43_rr_v2_review_cache.json').read_bytes())
texts = cache['text']
read = lambda name: json.loads(texts[name])
digest = lambda name: hashlib.sha256(texts[name].encode('utf-8')).hexdigest()
checks = 0


def check(value):
    global checks
    assert value, 'Audit check ' + str(checks + 1)
    checks += 1


def assignment(source, name):
    return ast.literal_eval(next(n.value for n in ast.parse(source).body
                                if isinstance(n, ast.Assign) and getattr(n.targets[0], 'id', '') == name))


r = read('result.json')
top = read('top1_result.json')
binding = read('source/CE_BINDING.json')
runtime = read('runtime_source_receipt.json')
check(read('run_status.json')['complete'] and 'failure.txt' not in texts)
check(r == read('rerank/result.json'))
check((r['status'], r['seed'], r['images']) == ('BASELINE_CE_TEST5000_RERANK_COMPLETE', 43, 5000))
check(r['CE_epoch'] == binding['epoch'] == top['epoch'] == 8)
check(r['checkpoint_sha256'] == binding['sha256'] == top['checkpoint_sha256'] == runtime['checkpoint_sha256'])
notebook = json.loads((P.parent / 'BASELINE_CE_SEED43_TEST5000_RERANK_RUNTIME_V2_2GPU.ipynb').read_bytes())
setup = ''.join(notebook['cells'][1]['source'])
expected = assignment(setup, 'SOURCE_SHA256')
check(read('source_receipt.json')['sha256'] == expected == runtime['embedded_sha256'])
for name, h in runtime['runtime_sha256'].items():
    check(digest('source/' + name) == h == cache['files']['source/' + name]['sha256'])
    if name not in runtime['generated_files']:
        check(h == expected[name])
check(set(runtime['generated_files']) == {'CE_BINDING.json', 'REPLAY_RECEIPTS.json'})
check(read('source/REPLAY_RECEIPTS.json')['checkpoint_sha256'] == r['checkpoint_sha256'])
identity = binding['identity']
reviewed_identity = json.loads((R / 'experiments/multiseed_completion/baseline43_review_cache/identity.json').read_bytes())
check(identity == reviewed_identity)
preflight = read('checkpoint_runtime_preflight.json')
policy = preflight['runtime_policy']
check(policy['training_torch'] == identity['software']['torch'] == '2.11.0+cu130')
check(policy['inference_torch'] == read('cuda_runtime.json')['torch_version'] == '2.11.0+cu128')
check(policy['reviewed_checkpoint_sha256'] == r['checkpoint_sha256'])
check(policy['bitwise_cross_build_equivalence_established'] is False)
for rank in (0, 1):
    check(read(f'runtime_policy_rank{rank}.json') == policy)

check(identity['source']['sha256'] == binding['source_sha256'] == assignment(setup, 'EXPECTED_CE_HASHES'))
for key, value in dict(seed=43, method='matched_visual_parallel3_xe10_v1', epochs=10,
                       global_batch=32, dropout=.2, decoder_layers=3, sharing=False,
                       sampler='image_grouped_43_plus_epoch', test_used=False).items():
    check(identity[key] == value)
history = binding['history']
check([row['epoch'] for row in history] == list(range(1, 11)))
best = max(history, key=lambda row: row['CIDEr'])
check((best['epoch'], best['CIDEr']) == (binding['epoch'], binding['CIDEr']))
lock = read('test_lock.json')
ids = lock['expected_test_ids']
check(len(ids) == len(set(ids)) == 5000 and ids == sorted(ids))
check((lock['seed'], lock['epoch'], lock['updates'], lock['beam_width'], lock['max_new_tokens'],
       lock['length_normalization'], lock['reranking']) == (43, 8, 8 * 17711, 5, 20, False, False))
check(lock['stage_receipt_sha256'] == digest('stage_receipt.json'))
check(read('stage_receipt.json')['output_files_sha256'] ==
      {name: digest(name) for name in ['vocabulary.json', 'test_references.json']})
check(len(read('vocabulary.json')) == 10000)
check([row['coco_id'] for row in read('test_references.json')] == ids)
for name, h in read('scoring_lock.json')['files_sha256'].items():
    check(digest(name) == h)
for phase in ['basic', 'meteor', 'spice', 'chair']:
    saved = read(phase + '.json')
    check(saved['images'] == 5000)
    for name, h in saved['input_sha256'].items():
        check(digest(name) == h)
    for key, value in saved['metrics'].items():
        check(abs(top['metrics'][key] - value) < 1e-12)
for key, value in top['metrics'].items():
    check(abs(r['metrics']['decoder_rank0'][key] - value) < 1e-12)
check(r['captioner_NLL'] == top['metrics']['NLL'] and 'NLL' not in r['metrics']['clip_object_fixed'])
workers = [read(f'worker{rank}.json') for rank in (0, 1)]
check(abs(sum(w['NLL_sum'] for w in workers) / sum(w['NLL_tokens'] for w in workers) - r['captioner_NLL']) < 1e-12)
all_beams = {}
provenance = read('rerank/candidate_provenance.json')
check(provenance['checkpoint_sha256'] == r['checkpoint_sha256'])
for rank, worker in enumerate(workers):
    check(worker['complete'] and worker['images'] == 2500 and worker['first_GPU_beam_path_check_passed'])
    check(worker['checkpoint_sha256'] == r['checkpoint_sha256'])
    check(worker['caption_sha256'] == digest(f'captions_rank{rank}.json'))
    check(worker['beams_sha256'] == digest(f'beams_rank{rank}.json') == provenance['beams_sha256'][str(rank)])
    beams, captions = read(f'beams_rank{rank}.json'), read(f'captions_rank{rank}.json')
    check([x['coco_id'] for x in beams] == [x['coco_id'] for x in captions] == ids[rank::2])
    for beam, caption in zip(beams, captions):
        check(beam['candidates'][0] == dict(ids=caption['ids'], caption=caption['caption'], logprob=caption['score']))
        all_beams[beam['coco_id']] = beam['candidates']
    rw = read(f'rerank/worker{rank}.json')
    check(rw['complete'] and rw['images'] == 2500 and rw['scored_pairs'] == 12500)
    check(rw['scores_sha256'] == digest(f'rerank/scores_rank{rank}.jsonl'))
chairs = {}
for policy, m in r['metrics'].items():
    sent = read(f'rerank/{policy}_chair_output.json')['sentences']
    chairs[policy] = {x['image_id']: x for x in sent}
    check(len(sent) == len(chairs[policy]) == 5000 and set(chairs[policy]) == set(ids))
    counts = dict(images=5000, hallucinated_captions=sum(bool(x['mscoco_hallucinated_words']) for x in sent),
                  hallucinated_mentions=sum(len(x['mscoco_hallucinated_words']) for x in sent),
                  object_mentions=sum(len(x['mscoco_generated_words']) for x in sent),
                  recalled_unique=sum(len(set(x['mscoco_gt_words']) & set(x['mscoco_generated_words'])) for x in sent),
                  reference_unique=sum(len(set(x['mscoco_gt_words'])) for x in sent))
    check(counts == m['counts'])
    check(m['CHAIRs'] == counts['hallucinated_captions'] / 5000)
    check(m['CHAIRi'] == counts['hallucinated_mentions'] / counts['object_mentions'])
    check(m['Recall'] == counts['recalled_unique'] / counts['reference_unique'])
    per = read(f'rerank/{policy}_cider_per_image.json')
    check([x['coco_id'] for x in per] == ids and abs(statistics.mean(x['CIDEr'] for x in per) - m['CIDEr']) < 1e-12)
    meteor = read(f'rerank/{policy}_meteor.json')
    check(len(meteor['per']) == 5000 and meteor['METEOR'] == m['METEOR'])
    selected = read(f'rerank/{policy}_captions.json')
    check([x['coco_id'] for x in selected] == ids)
    check(all(x['caption'] == chairs[policy][x['coco_id']]['caption'] for x in selected))
for phase, metric in [('spice', 'SPICE'), ('meteor', 'METEOR')]:
    per = read(phase + '_per_image.json')
    check([x['coco_id'] for x in per] == ids)
    check(all(math.isfinite(x['score']) for x in per))
    if metric == 'SPICE':
        check(abs(statistics.mean(x['score'] for x in per) - top['metrics'][metric]) < 1e-12)
    else:
        # METEOR's corpus score is not the arithmetic mean of sentence scores.
        check([x['score'] for x in per] == read('rerank/decoder_rank0_meteor.json')['per'])
rows = read('rerank/candidate_scores.json')
check([row['coco_id'] for row in rows] == ids)
check(read('rerank/selected_ranks.json') == [row['selected_rank'] for row in rows])
check(r['changes']['rank_histogram'] == {str(k):sum(row['selected_rank'] == k for row in rows) for k in range(5)})
check(r['changes']['changed_captions'] == sum(row['selected_rank'] != 0 for row in rows))
inputs = {row['coco_id']:row for row in read('rerank/inference_inputs.json')}
candidate_by_id = {row['coco_id']:row for row in rows}
for rank in (0, 1):
    scores = [json.loads(line) for line in texts[f'rerank/scores_rank{rank}.jsonl'].splitlines()]
    check([row['coco_id'] for row in scores] == ids[rank::2])
    for row in scores:
        candidate = candidate_by_id[row['coco_id']]
        check(row['image_sha256'] == inputs[row['coco_id']]['image_sha256'])
        check(row['clipscore'] == [x['clipscore'] for x in candidate['candidates']])
        check(row['selected_rank'] == candidate['selected_rank'])
vocabulary = read('vocabulary.json')
for row in rows:
    i, cs, k = row['coco_id'], row['candidates'], row['selected_rank']
    check(len(cs) == 5 and max(range(5), key=lambda j: cs[j]['combined_score']) == k)
    for rank, candidate in enumerate(cs):
        check(all(candidate[x] == all_beams[i][rank][x] for x in ['ids', 'caption', 'logprob']))
        tokens = []
        for token in candidate['ids']:
            if token == 2:
                break
            if token not in (0, 1):
                tokens.append(vocabulary[token])
        check(' '.join(tokens) == candidate['caption'])
        for raw_key, normalized_key in [('logprob', 'decoder_score'), ('clipscore', 'clip_score_normalized')]:
            values = [x[raw_key] for x in cs]
            expected_norm = 1. if max(values) == min(values) else (candidate[raw_key] - min(values)) / (max(values) - min(values))
            check(abs(candidate[normalized_key] - expected_norm) < 1e-12)
        check(abs(candidate['object_score'] - (candidate['object_consistency']['score'] + 1) / 2) < 1e-12)
        check(abs(candidate['combined_score'] - (.3 * candidate['decoder_score'] + .4 * candidate['clip_score_normalized'] + .3 * candidate['object_score'])) < 1e-12)
    check(cs[0]['caption'] == chairs['decoder_rank0'][i]['caption'])
    check(cs[k]['caption'] == chairs['clip_object_fixed'][i]['caption'])
    check(set(chairs['decoder_rank0'][i]['mscoco_gt_words']) == set(chairs['clip_object_fixed'][i]['mscoco_gt_words']))
a = {i for i in ids if chairs['decoder_rank0'][i]['mscoco_hallucinated_words']}
b = {i for i in ids if chairs['clip_object_fixed'][i]['mscoco_hallucinated_words']}
x, y = len(a - b), len(b - a)
check((x, y) == (r['changes']['CHAIR_repairs'], r['changes']['CHAIR_new_flags']))
n = x + y
pvalue = min(1., 2 * sum(math.comb(n, j) for j in range(min(x, y) + 1)) / 2 ** n)
other_path = R / '.git/m2_ce43_test_rr_success'
other = json.loads((R / 'experiments/m2_seed43_test_rerank/RESULT.json').read_bytes())
check(r['selector'] == other['selector'])
other_lock = json.loads((other_path / 'test_lock.json').read_bytes())
check(all(lock[k] == other_lock[k] for k in ['test_id_sha256', 'expected_test_ids', 'beam_width', 'max_new_tokens', 'length_normalization']))
for policy in ['decoder_rank0', 'clip_object_fixed']:
    other_chair = json.loads((other_path / f'rerank/{policy}_chair_output.json').read_bytes())['sentences']
    check(all(set(row['mscoco_gt_words']) == set(chairs[policy][row['image_id']]['mscoco_gt_words']) for row in other_chair))
for name in ['test_references.json', 'vocabulary.json', 'reference_ptb.json']:
    check(digest(name) == hashlib.sha256((other_path / name).read_bytes()).hexdigest())
other_environment = json.loads((other_path / 'environment.json').read_bytes())
for key in ['evaluator_files', 'java_archive_sha256', 'corenlp_archive_sha256']:
    check(top['environment'][key] == other_environment[key])
for name in ['rerank/clip_assets.json', 'rerank/inference_inputs.json']:
    current, prior = read(name), json.loads((other_path / name).read_bytes())
    if name.endswith('clip_assets.json'):
        check(all(current[k] == prior[k] for k in ['id', 'revision', 'files_sha256']))
    else:
        check(current == prior)
result = dict(r, evaluation_version='ducanh2403/2-vi-cai-kia-qua-nhieu/292', version_evidence='user confirmation',
              zip_sha256=cache['zip_sha256'], archive_files=len(cache['files']),
              VALID_best_CIDEr=binding['CIDEr'], VALID_history=[dict(epoch=x['epoch'], CIDEr=x['CIDEr']) for x in history],
              audit=dict(passed=True, assertions=checks, source_and_runtime_hashes=True, bound_CE10_history=True,
                         top1_replay=True, candidates=25000, captions=10000, score_normalization=True,
                         CHAIR_Recall_recomputed=True, CIDEr_per_image_means=True, same_M2_reference_vocab_scorers_CLIP_images=True,
                         local_model_or_scorer_executed=False, checkpoint_binary_independently_hashed=False,
                         full_CE_training_review_received=True),
              McNemar_exact=dict(repairs=x, new_flags=y, p_two_sided=pvalue, adjusted=False))
(P / 'RESULT.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
metrics = ['BLEU_1', 'BLEU_4', 'METEOR', 'ROUGE_L', 'CIDEr', 'SPICE', 'CHAIRs', 'CHAIRi', 'Recall']
with (P / 'COMPARISON.csv').open('w', encoding='utf-8-sig', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=['seed', 'model', 'policy'] + metrics)
    writer.writeheader()
    for model, source in [('Baseline', r), ('M1+M2', other)]:
        for policy in ['decoder_rank0', 'clip_object_fixed']:
            writer.writerow(dict(seed=43, model=model, policy=policy, **{k:100*source['metrics'][policy][k] for k in metrics}))
print(json.dumps(dict(passed=True, assertions=checks, best_epoch=r['CE_epoch'], checkpoint=r['checkpoint_sha256'], McNemar=result['McNemar_exact']), indent=2))
print((P / 'COMPARISON.csv').read_text(encoding='utf-8-sig'))
