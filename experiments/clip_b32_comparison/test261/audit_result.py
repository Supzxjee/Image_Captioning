"""Audit saved TEST output; no Torch, inference, retokenizing or metric scorers."""
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CACHE = HERE/'review_cache'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def close(a, b):
    assert math.isfinite(a) and math.isfinite(b) and abs(a-b)<1e-10, (a,b)


def audit():
    archive = read(HERE/'ZIP_MANIFEST.json')
    for item in archive['files']:
        assert sha(HERE/item['cached_text'])==item['sha256'], item['path']
    sources = read(CACHE/'source_receipt.json')
    expected_sources = read(HERE/'SOURCE_MANIFEST.json')
    assert sources['sha256']==expected_sources['sha256']
    for name, digest in sources['sha256'].items():
        assert sha(CACHE/'source'/name)==digest
    result = read(CACHE/'result.json')
    status = read(CACHE/'run_status.json')
    locked = read(CACHE/'test_lock.json')
    original_lock = read(CACHE/'source/TEST199_LOCK.json')
    checkpoint = read(CACHE/'checkpoint_source.json')
    receipt = read(CACHE/'stage_receipt.json')
    scoring = read(CACHE/'scoring_lock.json')
    expected_sha = expected_sources['checkpoint_sha256']
    assert status['complete'] and not status['training'] and not status['test_tuning']
    assert result['status']=='B32_BASELINE_V261_TEST5000_COMPLETE'
    assert result['images']==5000 and result['epoch']==10 and not result['training'] and not result['reranking']
    assert result['source_version']==checkpoint['version']=='ducanh2403/2-vi-cai-kia-qua-nhieu/261'
    assert locked['checkpoint_sha256']==checkpoint['sha256']==result['checkpoint_sha256']==scoring['checkpoint_sha256']==expected_sha
    assert locked['method']=='visual_b32_text_b16_baseline_xe10_v1' and locked['seed']==42 and locked['updates']==177110
    for key in ('expected_test_ids','test_id_sha256','beam_width','max_new_tokens','length_normalization','reranking'):
        assert locked[key]==original_lock[key]
    assert locked['stage_receipt_sha256']==sha(CACHE/'stage_receipt.json')
    assert receipt['method']==locked['method'] and not receipt['TRAIN_VALID_features_read']
    for name, digest in receipt['output_files_sha256'].items():
        assert sha(CACHE/name)==digest
    for name, digest in scoring['files_sha256'].items():
        assert sha(CACHE/name)==digest
    workers = [read(CACHE/f'worker{r}.json') for r in (0,1)]
    assert all(w['complete'] and w['images']==2500 and not w['training'] and w['first_GPU_beam_path_check_passed'] and w['checkpoint_sha256']==expected_sha for w in workers)
    assert workers[0]['runtime_policy']==workers[1]['runtime_policy']==result['runtime_policy']
    rows = []
    words = read(CACHE/'vocabulary.json')
    checked_beams = 0
    for rank, worker in enumerate(workers):
        assert sha(CACHE/f'captions_rank{rank}.json')==worker['caption_sha256']
        assert sha(CACHE/f'beams_rank{rank}.json')==worker['beams_sha256']
        part = read(CACHE/f'captions_rank{rank}.json')
        beams = read(CACHE/f'beams_rank{rank}.json')
        assert len(part)==len(beams)==2500
        mapping = {r['coco_id']:r for r in part}
        for row in beams:
            candidates = row['candidates']
            assert len(candidates)==5
            assert all(candidates[i]['logprob']>=candidates[i+1]['logprob'] for i in range(4))
            for candidate in candidates:
                ids = candidate['ids']
                assert ids[0]==1 and 2<=len(ids)<=21 and math.isfinite(candidate['logprob'])
                tokens = []
                for word in ids[1:]:
                    if word==2:break
                    if word>1:tokens.append(words[word])
                assert candidate['caption']==' '.join(tokens)
                checked_beams += 1
            top = mapping[row['coco_id']]
            assert (top['caption'],top['ids'])==(candidates[0]['caption'],candidates[0]['ids'])
            close(top['score'],candidates[0]['logprob'])
        rows += part
    assert sorted(rows,key=lambda r:r['coco_id'])==read(CACHE/'captions.json')
    ids = {r['coco_id'] for r in rows}
    assert len(rows)==len(ids)==5000 and sorted(ids)==locked['expected_test_ids']
    references = read(CACHE/'test_references.json')
    assert len(references)==5000 and {r['coco_id'] for r in references}==ids
    assert set(read(CACHE/'reference_ptb.json'))==set(read(CACHE/'caption_ptb.json'))=={str(i) for i in ids}
    combined = {}
    for mode in ('basic','meteor','spice','chair'):
        point = read(CACHE/(mode+'.json'))
        assert point['images']==5000 and point['input_sha256']==scoring['files_sha256']
        combined.update(point['metrics'])
    assert set(combined)==set(result['metrics'])-{'NLL'}
    for name, value in combined.items():close(value,result['metrics'][name])
    close(result['metrics']['NLL'],sum(w['NLL_sum'] for w in workers)/sum(w['NLL_tokens'] for w in workers))
    for mode in ('cider','meteor','spice'):
        per = read(CACHE/(mode+'_per_image.json'))
        assert len(per)==5000 and {r['coco_id'] for r in per}==ids
        key = 'CIDEr' if mode=='cider' else 'score'
        assert all(math.isfinite(r[key]) for r in per)
        if mode in ('cider','spice'):close(sum(r[key] for r in per)/5000,result['metrics'][mode.upper() if mode=='spice' else 'CIDEr'])
    chair = read(CACHE/'chair_output.json')
    mapping = {r['coco_id']:r['caption'] for r in rows}
    sentences = chair['sentences']
    assert len(sentences)==5000 and {s['image_id'] for s in sentences}==ids
    assert all(s['caption']==mapping[s['image_id']] for s in sentences)
    counts = dict(images=5000,hallucinated_captions=sum(bool(s['mscoco_hallucinated_words']) for s in sentences),
        hallucinated_mentions=sum(len(s['mscoco_hallucinated_words']) for s in sentences),
        object_mentions=sum(len(s['mscoco_generated_words']) for s in sentences),
        recalled_unique=sum(len(set(s['mscoco_generated_words'])&set(s['mscoco_gt_words'])) for s in sentences),
        reference_unique=sum(len(set(s['mscoco_gt_words'])) for s in sentences))
    assert counts==result['chair_counts']==read(CACHE/'chair_counts.json')
    for key, a, b in [('CHAIRs',counts['hallucinated_captions'],5000),('CHAIRi',counts['hallucinated_mentions'],counts['object_mentions']),('Recall',counts['recalled_unique'],counts['reference_unique'])]:
        close(a/b,result['metrics'][key]);close(a/b,chair['overall_metrics'][key])
    b16 = read(ROOT/'experiments/matched_visual_baseline/TEST_RESULT.json')
    old_cache = ROOT/'experiments/matched_visual_baseline/test_review_cache'
    for key in ('pycocoevalcap','java_archive_sha256','corenlp_archive_sha256','corenlp_version','evaluator_files'):
        assert b16['environment'][key]==result['environment'][key], key
    for name in ('vocabulary.json','test_references.json','reference_ptb.json'):
        assert sha(CACHE/name)==sha(old_cache/name), name
    old_lock = read(old_cache/'test_lock.json')
    for key in ('expected_test_ids','test_id_sha256','beam_width','max_new_tokens','length_normalization','reranking'):
        assert locked[key]==old_lock[key], key
    source = receipt['sources'][0]
    assert source['features_shape']==[5000,50,768] and source['patches']==49 and source['raw_tokens']==50
    assert source['cls_removed'] and not source['encoder_independently_verified']
    assert source['path']=='/kaggle/input/datasets/vuthetam/clip-vit-b32-test-v-features-mscoco-14/test_visual_features.h5'
    assert source['features_dtype']=='float16' and receipt['images']==5000
    header = read(CACHE/'b32_TEST_h5_header.json')
    assert not header['attrs'].get('model_id')
    assert read(CACHE/'smoke.json')['passed']
    train = read(ROOT/'experiments/clip_b32_comparison/BASELINE_V261_RESULT.json')
    assert train['result']['best_epoch']==10 and not train['result']['test_used']
    assert train['history'][-1]['epoch']==10
    assert max(train['history'],key=lambda r:r['CIDEr100'])['epoch']==10
    b = result['metrics']
    assert {'BLEU_1','BLEU_4','METEOR','ROUGE_L','CIDEr','SPICE','CHAIRs','CHAIRi'} <= b.keys()
    for key,value in result['display_x100'].items():close(value,100*b[key])
    delta = {k:(b[k]-b16['metrics'][k])*(1 if k=='NLL' else 100) for k in b}
    report = dict(result, test_output_source='ducanh2403/2-vi-cai-kia-qua-nhieu/262',
        archive_sha256=archive['zip_sha256'],
        audit=dict(cached_text_files_SHA_verified=len(archive['files']),source_files=len(sources['sha256']),
            all_source_payload_sha_verified=True,scoring_and_worker_hashes_verified=True,
            caption_rows_checked=5000,beam_candidates_checked=checked_beams,CHAIR_captions_checked=5000,
            CIDEr_SPICE_means_and_NLL_verified=True,CHAIR_counts_verified=True,
            same_fixed_TEST_cohort_vocabulary_references_and_decode_as_B16=True,
            same_evaluator_file_digests_as_B16=True,
            local_torch_or_inference=False,local_scorers_rerun=False,checkpoint_binary_present=False,
            raw_H5_and_staged_arrays_present=False,encoder_independently_verified=False),
        timing=dict(stage_seconds=receipt['seconds'],max_worker_seconds=max(w['seconds'] for w in workers),
            worker_scope='decode + teacher-forced NLL, excludes setup/patch staging/CPUmetrics; not quota billing'),
        comparison=dict(split='Karpathy TEST5000',seed=42,caption_policy='beam top1 before SCST and rerank',
            B16_matched_baseline_checkpoint='ducanh3/notebook7bc83c4c76/188',
            B16_matched_baseline_test_output='ducanh3/notebook7bc83c4c76/189',
            B16_metrics=b16['metrics'],B32_minus_B16_points=delta,
            B32_mean_words=sum(len(r['caption'].split()) for r in rows)/5000,
            limits=['One seed. B32 Full not received: no M2/M3 improvement can be inferred yet.',
                    'Baseline versus Full assesses M2+M3 jointly; M2-only versus Full assesses incremental M3.',
                    'B32 and B16 cached features have different producers; not an isolated patch-size experiment.',
                    'H5 has no model_id. B32 identity is user declared, not independently verified.',
                    'Previous project TEST development exposure; no untouched final holdout claim.',
                    'CHAIR measures object hallucination; no action/relation correctness claim.',
                    'Checkpoint and stage SHA are runtime receipts; binary files absent from review ZIP.']))
    (HERE/'RESULT.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(audit=report['audit'],metrics100=report['display_x100'],delta=delta,timing=report['timing']),ensure_ascii=False,indent=2))
    return report


if __name__=='__main__':
    audit()
