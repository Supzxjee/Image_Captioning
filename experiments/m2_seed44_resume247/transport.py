"""Checkpoint/log alignment before model load. Stdlib only."""
import hashlib,json,shutil,os
from pathlib import Path
LATEST='135475203549d41e0c076a870a9b052a3fde387a2a1b5c3c20c58064633b2802'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def log_prefix(raw,update,expected):
    if hashlib.sha256(raw).hexdigest()==expected:return raw,0
    lines=raw.splitlines(keepends=True);kept=[];discarded=0;tail=False
    for line in lines:
        row=json.loads(line)
        if type(row.get('updates')) is not int:raise ValueError('Missing log update cursor')
        if row['updates']<=update:
            if tail:raise ValueError('Training log is not an ordered checkpoint prefix')
            kept.append(line)
        else:tail=True;discarded+=1
    prefix=b''.join(kept)
    if hashlib.sha256(prefix).hexdigest()!=expected:raise ValueError('Log prefix does not match checkpoint receipt')
    return prefix,discarded
def stage(root,scratch,out,link_weights=True):
    root=Path(root);scratch=Path(scratch);out=Path(out)
    receipt=json.loads((root/'checkpoint_receipt.json').read_text());state=json.loads((root/'progress.json').read_text())
    if receipt['sha256']!=LATEST or digest(root/'checkpoint.bin')!=LATEST:raise ValueError('Need reviewed v247 latest checkpoint')
    wanted=dict(epoch=10,batch_cursor=5101,phase='train',updates=164500,caption_events=5263955)
    if any(state.get(k)!=v for k,v in wanted.items()) or receipt['updates']!=164500:raise ValueError('Wrong reviewed v247 cursor')
    raw=(root/'training.jsonl').read_bytes();prefix,tail=log_prefix(raw,164500,receipt['training_log_sha256'])
    audit=out/'resume_log_audit';audit.mkdir();(audit/'training_full_original.jsonl').write_bytes(raw)
    dest=scratch/'resume_aligned'
    def copy(src,target):
        if Path(src).suffix=='.bin' and link_weights:os.symlink(Path(src).resolve(),target)
        else:shutil.copy2(src,target)
    shutil.copytree(root,dest,copy_function=copy)
    (dest/'training.jsonl').write_bytes(prefix)
    record=dict(original_root=str(root),aligned_root=str(dest),checkpoint_sha256=LATEST,updates=164500,
        original_log_sha256=hashlib.sha256(raw).hexdigest(),aligned_log_sha256=hashlib.sha256(prefix).hexdigest(),
        trailing_unsaved_log_records=tail,original_preserved=True,weights_modified=False)
    (out/'resume_log_alignment.json').write_text(json.dumps(record,indent=2));return dest
