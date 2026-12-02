"""Cache this review's bounded text once; never load checkpoint binaries."""
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parent
SOURCE = Path(r'C:\Users\leduc\Downloads\b32_baseline_seed42_run1_review.zip')
CACHE = ROOT / 'baseline_run1_review_cache'
MANIFEST = ROOT / 'BASELINE_RUN1_ZIP_MANIFEST.json'

def main():
    digest = hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    if MANIFEST.exists():
        prior = json.loads(MANIFEST.read_text(encoding='utf-8'))
        if prior['zip_sha256'] != digest:
            raise ValueError('Review ZIP changed; preserve the previous review before proceeding')
        print(json.dumps(prior, ensure_ascii=False, indent=2))
        return
    records = []
    with zipfile.ZipFile(SOURCE) as archive:
        for entry in archive.infolist():
            path = PurePosixPath(entry.filename)
            if path.is_absolute() or '..' in path.parts or '\\' in entry.filename:
                raise ValueError('Unsafe ZIP path')
            if entry.is_dir():
                continue
            record = dict(path=entry.filename, bytes=entry.file_size)
            if path.suffix.lower() in {'.json', '.jsonl', '.log', '.txt', '.csv', '.py', '.md'}:
                if entry.file_size > 10_000_000:
                    raise ValueError('Text file exceeds bounded cache size')
                data = archive.read(entry)
                data.decode('utf-8')
                target = CACHE.joinpath(*path.parts)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
                record['sha256'] = hashlib.sha256(data).hexdigest()
                record['cached_text'] = str(target.relative_to(ROOT))
            records.append(record)
    result = dict(source=str(SOURCE), zip_sha256=digest, files=records,
                  model_or_checkpoint_loaded=False)
    MANIFEST.write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))

if __name__ == '__main__':
    main()
