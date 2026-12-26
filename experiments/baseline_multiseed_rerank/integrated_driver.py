"""Post-CE orchestration only; no neural or scoring imports."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback
import zipfile


def run_after_training(train_output, train_complete, deadline, code, expected_sha256, run, test_output):
    train_output, test_output = Path(train_output), Path(test_output)
    orchestration = train_output / 'post_training'
    orchestration.mkdir(exist_ok=True)
    status = dict(schema='baseline_ce44_train_test_rerank_v1', seed=44,
                  train_complete=bool(train_complete), test_rerank_complete=False,
                  train_output=str(train_output), test_output=str(test_output),
                  evaluation_script_sha256=expected_sha256, training_restarted=False)
    review = train_output.parent / 'baseline_ce_seed44_full10_test_rerank_review.zip'
    try:
        if not train_complete:
            raise ValueError('CE10 incomplete: preserve training output; no TEST/rerank')
        state = json.loads((train_output / 'progress.json').read_text())
        identity = json.loads((train_output / 'identity.json').read_text())
        result = json.loads((train_output / 'result.json').read_text())
        if (identity.get('seed'), identity.get('method'), state.get('updates'),
            state.get('epoch'), state.get('phase'), state.get('caption_events'),
            result.get('status')) != (
                44, 'matched_visual_parallel3_xe10_v1', 177110, 11, 'train',
                5667470, 'MATCHED_VISUAL_PARALLEL3_XE10_COMPLETE'):
            raise ValueError('Need completed matching baseline44 CE10 before TEST/rerank')
        if hashlib.sha256(code.encode('utf-8')).hexdigest() != expected_sha256:
            raise ValueError('Changed integrated evaluation script')
        seconds = min(4 * 3600, deadline - time.monotonic() - 60)
        if seconds < 300:
            raise TimeoutError('No evaluation budget remaining; keep CE output and use separate eval notebook')
        script = orchestration / 'evaluate_completed_ce44.py'
        script.write_bytes(code.encode('utf-8'))
        env = os.environ.copy()
        env.update(BASELINE_COMPLETED_CE_ROOT=str(train_output), BASELINE_EVAL_HOURS=str(seconds / 3600))
        status['evaluation_seconds_cap'] = seconds
        run([sys.executable, '-u', script], seconds + 30, env)
        evaluation = json.loads((test_output / 'result.json').read_text())
        best = json.loads((train_output / 'best_receipt.json').read_text())
        if (evaluation.get('status'), evaluation.get('seed'), evaluation.get('CE_epoch'),
            evaluation.get('checkpoint_sha256')) != (
                'BASELINE_CE_TEST5000_RERANK_COMPLETE', 44, best['epoch'], best['sha256']):
            raise ValueError('Integrated TEST/rerank endpoint differs from VALID-selected CE44')
        status.update(test_rerank_complete=True, best_epoch=best['epoch'], checkpoint_sha256=best['sha256'])
    except BaseException:
        (orchestration / 'failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        raise
    finally:
        (orchestration / 'pipeline_status.json').write_text(json.dumps(status, indent=2), encoding='utf-8')
        with zipfile.ZipFile(review, 'w', zipfile.ZIP_DEFLATED) as archive:
            for prefix, root in [('train', train_output), ('test', test_output)]:
                if root.is_dir():
                    for path in sorted(root.rglob('*')):
                        if path.is_file() and path.suffix in ('.json', '.jsonl', '.log', '.txt', '.py', '.md'):
                            archive.write(path, str(Path(prefix) / path.relative_to(root)))
        print('SEND COMBINED REVIEW:', review, flush=True)
        print('KEEP BOTH OUTPUTS:', train_output, test_output, flush=True)
        print('TRAIN + TEST/RERANK COMPLETE' if status['test_rerank_complete'] else
              'TEST/RERANK INCOMPLETE; preserve CE checkpoint and evaluation artifacts', flush=True)
    return status
