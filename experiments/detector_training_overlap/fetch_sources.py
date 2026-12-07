"""Download published metadata only; never import detector/model code."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen
import hashlib
import json

HERE = Path(__file__).resolve().parent
JOBS = [
    ('coco2017labels.zip', 'https://github.com/ultralytics/assets/releases/download/v0.0.0/coco2017labels.zip'),
    ('objectdetectioncache.download', 'https://www.kaggle.com/api/v1/datasets/download/ducanh2403/objectdetectionecache/objectdetectioncache.json?datasetVersionNumber=1'),
    ('coco.yaml', 'https://raw.githubusercontent.com/ultralytics/ultralytics/main/ultralytics/cfg/datasets/coco.yaml'),
    ('instances_val2017.json', 'https://huggingface.co/datasets/merve/coco/resolve/9e50abcdc1361852f34841af4939cbcd2d37c92f/annotations/instances_val2017.json'),
]


def fetch(job):
    name, url = job
    target = HERE / 'source' / name
    try:
        with urlopen(url, timeout=60) as response, target.open('wb') as stream:
            while chunk := response.read(1024 * 1024):
                stream.write(chunk)
        return dict(name=name, url=url, bytes=target.stat().st_size,
                    sha256=hashlib.sha256(target.read_bytes()).hexdigest())
    except Exception as error:
        return dict(name=name, url=url, error=repr(error))


if __name__ == '__main__':
    assert len({name for name, _ in JOBS}) == len(JOBS)
    with ThreadPoolExecutor(max_workers=3) as pool:
        receipts = []
        for receipt in pool.map(fetch, JOBS):
            receipts.append(receipt)
            print(json.dumps(receipt), flush=True)
    (HERE / 'FETCH_RECEIPT.json').write_text(json.dumps(receipts, indent=2) + '\n', encoding='utf-8')
