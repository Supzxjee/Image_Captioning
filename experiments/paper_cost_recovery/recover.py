"""Recover a CE worker-time lower bound from sealed logs, using stdlib only."""
import hashlib
import json
from pathlib import Path
import zipfile

P = Path(__file__).resolve().parent
R = P.parents[1]


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read_archive(path, expected_sha):
    blob = path.read_bytes()
    assert sha(blob) == expected_sha, 'Changed review archive'
    with zipfile.ZipFile(path) as z:
        names = ['training.jsonl', 'checkpoint_receipt.json', 'progress.json']
        names += [n for n in ['training_complete.json'] if n in z.namelist()]
        data = {n: z.read(n) for n in names}
    receipt = json.loads(data['checkpoint_receipt.json'])
    assert sha(data['training.jsonl']) == receipt['training_log_sha256']
    rows = [json.loads(line) for line in data['training.jsonl'].splitlines() if line]
    return data, rows, receipt


def main():
    prior = R/'experiments/clip_patch_baseline'
    a = json.loads((prior/'CSA_PER_CAPTION_H5_SEED43_RUN1_RESULT.json').read_bytes())
    b = json.loads((prior/'CSA_PER_CAPTION_H5_SEED43_FULL_XE10_RESULT.json').read_bytes())
    paths = [Path('C:/Users/leduc/Downloads/csa_per_caption_h5_seed43_run1_review.zip'),
             Path('C:/Users/leduc/Downloads/18-11/csa_per_caption_h5_seed43_resume178_review.zip')]
    first, r1, rec1 = read_archive(paths[0], a['zip_sha256'])
    second, r2, rec2 = read_archive(paths[1], b['zip_sha256'])
    assert second['training.jsonl'].startswith(first['training.jsonl'])
    assert r2[:len(r1)] == r1
    new = r2[len(r1):]
    assert b['resume_source']['checkpoint_sha256'] == rec1['sha256']
    assert all(x['updates'] > rec1['updates'] for x in new)
    assert all(x['seconds'] <= y['seconds'] for x, y in zip(r1, r1[1:]))
    assert all(x['seconds'] <= y['seconds'] for x, y in zip(new, new[1:]))
    complete = json.loads(second['training_complete.json'])
    assert complete['updates'] == rec2['updates'] == 177110
    assert complete['epoch'] == 11 and len(complete['history']) == 10
    assert new[-1]['updates'] == 177110
    seconds_first_min = r1[-1]['seconds']
    seconds_second = complete['worker_seconds']
    assert seconds_second > new[-1]['seconds']
    minimum = seconds_first_min + seconds_second
    result = dict(
        status='HISTORICAL_LOG_AUDIT_COMPLETE_NOT_NEW_GPU_MEASUREMENT',
        source_versions=['ducanh3/notebook7bc83c4c76/178', 'ducanh3/notebook7bc83c4c76/179'],
        sources=[dict(path=str(path), sha256=value['zip_sha256']) for path, value in zip(paths, [a,b])],
        first_segment=dict(last_logged_update=r1[-1]['updates'], checkpoint_update=rec1['updates'],
                           unlogged_updates=rec1['updates']-r1[-1]['updates'],
                           minimum_worker_seconds=seconds_first_min, exact_end_not_saved=True),
        resumed_segment=dict(worker_seconds=seconds_second, start_update=rec1['updates'],
                             end_update=complete['updates'], new_log_records=len(new)),
        total_worker_seconds_lower_bound=minimum,
        total_worker_hours_lower_bound=minimum/3600,
        table_value='>= 13.7 hours (lower bound)',
        scope='Sum of worker wall times; includes in-worker validation/checkpointing; excludes notebook setup and final post-worker metrics. Not GPU-hours or pure optimization time.',
        baseline_clip=dict(status='NOT_APPLICABLE', reason='Reported baseline uses decoder top1, without CLIP reranking; not a missing measurement.'),
        local_model_run=False, new_gpu_run=False,
        checks=['Archive SHA verified','Training logs match checkpoint receipts','Resume checkpoint linked',
                'Copied log prefix counted once','Monotonic clocks within each invocation',
                '177110 updates and ten epochs complete','No imputation of first-segment tail'])
    (P/'RESULT.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf8')
    report = f'''# Hai ô còn trống trong bảng chi phí

| Ô | Kết quả kiểm tra |
|---|---|
| CE RCP-Cap seed43, 10 epoch | **Ít nhất {minimum/3600:.1f} giờ** thời gian worker qua v178 và v179. Đây là cận dưới, không phải phép đo đầy đủ. |
| Chấm CLIP của mô hình cơ sở | **Không áp dụng**: cấu hình cơ sở trong bảng không dùng CLIP để rerank. |

V178 ghi đến update {r1[-1]['updates']}: {seconds_first_min:.9f} giây. Checkpoint ở update {rec1['updates']}, nên còn {rec1['updates']-r1[-1]['updates']} update không có mốc kết thúc. V179 học tiếp đến update177110 và lưu đủ thời gian worker {seconds_second:.9f} giây. Tổng cận dưới: {minimum:.9f} giây = {minimum/3600:.9f} giờ. Không cộng lại phần log v178 đã được chép vào v179.

Không thể khôi phục số chính xác còn thiếu bằng cách đo checkpoint hiện tại. Chạy lại10epoch sẽ đo một lần train khác. Nếu cần số đo mới trong cùng điều kiện, cần một lượt benchmark riêng do người dùng chạy, với timer cho từng phiên và lưu đủ lúc dừng/resume.

Đề nghị điền CE `≥13,7` kèm chú thích cận dưới; CLIP cơ sở ghi `Không dùng`. Chú thích hai dấu trống cùng là“chưa có phép đo đầy đủ” trước đây không chính xác. Chưa sửa bản thảo. Không chạy Torch, mô hình, scorer hoặc Kaggle.
'''
    (P/'REPORT.md').write_text(report, encoding='utf8')
    print(json.dumps({k:result[k] for k in ['total_worker_seconds_lower_bound','total_worker_hours_lower_bound','baseline_clip']}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
