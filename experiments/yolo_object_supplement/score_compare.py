"""USER-RUN metrics on saved paired captions; no model import or inference."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from real_bank_data import read, save, sha
from saved_quality_data import check_rows, chair_counts
from experiment_data import CHECKPOINT_SHA


def score(cfg, arm):
    from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    out = Path(cfg['output']); target = out / arm; cohort = read(out / 'cohort.json')
    rows = sorted(read(target / 'captions.json'), key=lambda r: r['coco_id'])
    check_rows(rows, cohort['valid_ids']); receipt = read(target / 'worker.json')
    if not receipt['complete'] or receipt['source_checkpoint_sha256'] != CHECKPOINT_SHA or receipt['captions_sha256'] != sha(target / 'captions.json') or receipt['cohort_sha256'] != cohort['sha256']:
        raise ValueError('Wrong/incomplete caption receipt')
    full = read(cfg['cached_reference_ptb']); refs = {str(i): full[str(i)] for i in sorted(cohort['valid_ids'])}
    hyp = PTBTokenizer().tokenize({str(r['coco_id']): [dict(caption=r['caption'])] for r in rows})
    save(target / 'reference_ptb.json', refs); save(target / 'caption_ptb.json', hyp)
    bleu, _ = Bleu(4).compute_score(refs, hyp); cider, values = Cider().compute_score(refs, hyp); rouge, _ = Rouge().compute_score(refs, hyp)
    save(target / 'cider_per_image.json', [dict(coco_id=int(i), CIDEr=float(v)) for i, v in zip(refs, values)])
    source = target / 'chair_input.json'; result = target / 'chair_output.json'; chair = Path(cfg['chair'])
    save(source, [dict(image_id=r['coco_id'], caption=r['caption']) for r in rows])
    subprocess.run([sys.executable, '-u', str(chair / 'chair.py'), '--cap_file', str(source), '--cache', str(chair / 'chair.pkl'), '--save_path', str(result)], cwd=chair, check=True, timeout=600)
    point, counts = chair_counts(read(result), rows)
    metrics = dict(BLEU_1=float(bleu[0]), BLEU_4=float(bleu[3]), ROUGE_L=float(rouge), CIDEr=float(cider), **point, mean_words=receipt['mean_words'])
    if not all(np.isfinite(v) for v in metrics.values()):
        raise ValueError('Nonfinite metrics')
    save(target / 'metrics.json', dict(metrics=metrics, counts=counts, images=1000, cohort_sha256=cohort['sha256'],
         metric_scope='VALID1000 subset IDF; not comparable to TEST/VALID5000 raw CIDEr', caption_sha256=sha(target / 'captions.json')))


def compare(cfg):
    out = Path(cfg['output']); cohort = read(out / 'cohort.json'); ids = sorted(cohort['valid_ids'])
    receipts = [read(out / a / 'worker.json') for a in ('native', 'supplement')]
    preflights = [read(out / a / 'preflight.json') for a in ('native', 'supplement')]
    if not all(r['complete'] and r['weights_unchanged'] and r['images'] == 1000 and r['source_checkpoint_sha256'] == CHECKPOINT_SHA for r in receipts):
        raise ValueError('No ranking of incomplete arms')
    if receipts[0]['model_tensor_sha256'] != receipts[1]['model_tensor_sha256'] or preflights[0]['patch_batch_sha256'] != preflights[1]['patch_batch_sha256']:
        raise ValueError('Arms differ in model weights or input patches')
    captions = {a: {r['coco_id']: r['caption'] for r in read(out / a / 'captions.json')} for a in ('native', 'supplement')}
    changed = set(cohort['changed_ids'])
    unchanged_differences = [i for i in ids if i not in changed and captions['native'][i] != captions['supplement'][i]]
    metrics = {a: read(out / a / 'metrics.json')['metrics'] for a in captions}
    cider = {a: {r['coco_id']: r['CIDEr'] for r in read(out / a / 'cider_per_image.json')} for a in captions}
    flags = {a: {r['image_id']: bool(r['mscoco_hallucinated_words']) for r in read(out / a / 'chair_output.json')['sentences']} for a in captions}
    values = np.asarray([[cider['supplement'][i] - cider['native'][i], int(flags['supplement'][i]) - int(flags['native'][i])] for i in ids])
    rng = np.random.default_rng(20261130)
    samples = np.concatenate([values[rng.integers(0, 1000, size=(250, 1000))].mean(1) for _ in range(40)])
    interval = np.quantile(samples, [.025, .975], axis=0).T.tolist()
    delta = {k: metrics['supplement'][k] - metrics['native'][k] for k in metrics['native']}
    gates = dict(CIDEr_gain_at_least_half_point=delta['CIDEr'] >= .005,
                 no_extra_CHAIRs_flags=delta['CHAIRs'] <= 1e-12,
                 caption_length_at_least95percent=metrics['supplement']['mean_words'] >= .95 * metrics['native']['mean_words'],
                 nonempty_additions=bool(changed), unchanged_input_caption_differences_zero=not unchanged_differences)
    lock = read(Path(__file__).with_name('VALID_LOCK.json'))
    baseline_sha = hashlib.sha256(json.dumps(sorted(captions['native'].items()), separators=(',', ':')).encode()).hexdigest()
    save(out / 'comparison.json', dict(status='YOLO_OBJECT_SUPPLEMENT_VALID1000_COMPLETE', metrics=metrics, candidate_minus_native=delta,
        paired_CI95=dict(CIDEr=interval[0], CHAIRs=interval[1]), gates=gates, numerical_continue_gate=all(gates.values()),
        changed_input_images=len(changed), changed_captions=sum(captions['native'][i] != captions['supplement'][i] for i in ids),
        unchanged_input_caption_differences=unchanged_differences,
        archived_v202_native_caption_hash_matches=baseline_sha == lock['native_caption_pairs_sha256'],
        cleared_CHAIR_flags=sum(flags['native'][i] and not flags['supplement'][i] for i in ids),
        new_CHAIR_flags=sum(not flags['native'][i] and flags['supplement'][i] for i in ids),
        changed_subset_descriptive=dict(images=len(changed), CIDEr_delta=float(values[[i in changed for i in ids], 0].mean()) if changed else None),
        scope='Frozen inference intervention, reused VALID1000. No train/TEST/rerank or proof of architecture improvement.',
        next='Review paired caption changes/uncertainty before any scale-up; no automatic next run.'))
    print('PAIRED VALID:', metrics, 'gates:', gates, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('config'); parser.add_argument('arm', nargs='?'); args = parser.parse_args()
    if args.arm:
        score(read(args.config), args.arm)
    else:
        compare(read(args.config))
