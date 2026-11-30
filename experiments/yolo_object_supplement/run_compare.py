"""USER-RUN frozen VALID inference. One independent input arm per GPU; no training/DDP."""
import argparse
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from real_bank_data import read, save, sha
from experiment_data import CHECKPOINT_SHA, VERSION
from coverage_data import canonical_sha


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(cfg):
    import torch
    from cuda_runtime_guard import check_runtime
    from csa_patch_model import CSAPatchCaptioner
    from semantic_data import SemanticContext
    from patch_beam import beam_search, check_paths, text_from_ids
    rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or rank not in (0, 1):
        raise ValueError('Two GPUs required; independent inference arms only')
    check_runtime(Path(cfg['output']), rank)
    torch.cuda.set_device(rank); device = torch.device('cuda', rank); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True); torch.manual_seed(20261130); torch.cuda.manual_seed_all(20261130)
    if str(torch.__version__) not in ('2.11.0+cu128', '2.11.0+cu130'):
        raise RuntimeError('Unreviewed Torch build; preserve log, no blind reinstall')
    out = Path(cfg['output']); arm = ('native', 'supplement')[rank]; target = out / arm; target.mkdir()
    cohort = read(out / 'cohort.json')
    if canonical_sha({k: v for k, v in cohort.items() if k != 'sha256'}) != cohort['sha256'] or cohort['sha256'] != cfg['cohort_sha256']:
        raise ValueError('Changed cohort')
    if sha(cfg['checkpoint_root']) != CHECKPOINT_SHA:
        raise ValueError('Changed exact202 checkpoint')
    ck = torch.load(cfg['checkpoint_root'], map_location='cpu', weights_only=False)
    if (ck.get('epoch') != 2 or ck.get('updates') != 7082
            or ck.get('parent_sha256') != '5b8d33fc0b26f2c77ad1cee4a58d3e4a718f13107a2d2bd9a0884c427faed88c'
            or ck.get('source_sha256') != 'a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'):
        raise ValueError('Wrong SCST2 export lineage')
    words = read(out / 'vocabulary.json')
    if sha(out / 'vocabulary.json') != cfg['vocabulary_sha256'] or len(words) != 10000:
        raise ValueError('Wrong vocabulary')
    model = CSAPatchCaptioner(len(words), ck['model']['core.nouns'], ck['model']['core.verbs'])
    model.load_state_dict(ck['model'], strict=True); model.requires_grad_(False)
    if sum(p.numel() for p in model.parameters()) != 53183736 or any(p.requires_grad for p in model.parameters()):
        raise ValueError('Architecture/parameter/frozen scope changed')
    before = tensor_hash(model.state_dict()); model = model.to(device).eval()
    context = SemanticContext(cfg['stage'] if rank == 0 else cfg['augmented_stage'])
    patches = np.load(Path(cfg['stage']) / 'patches.npy', mmap_mode='r', allow_pickle=False)
    ids = np.load(Path(cfg['stage']) / 'ids.npy', allow_pickle=False)
    rows = []; started = time.monotonic(); deadline = started + cfg['worker_seconds']
    with torch.inference_mode():
        for offset in range(0, 1000, 8):
            if time.monotonic() >= deadline - 30:
                raise TimeoutError('VALID decode cap; keep saved captions')
            chosen = np.asarray(cohort['valid_rows'][offset:offset + 8])
            local = chosen if rank == 0 else np.arange(offset, offset + len(chosen))
            x = torch.from_numpy(np.array(patches[chosen], np.float32, copy=True)).to(device)
            prompt = context.images(local, device)
            if offset == 0:
                save(target / 'preflight.json', dict(passed=True, checkpoint_sha256=CHECKPOINT_SHA,
                    frozen=True, parameters=53183736, model_tensor_sha256=before, patch_batch_sha256=hashlib.sha256(x.cpu().numpy().tobytes()).hexdigest(),
                    cohort_sha256=cohort['sha256'], torch=str(torch.__version__), source_hashes=cfg['source_hashes']))
            memory = model.encode(x, prompt); sequences, scores = beam_search(model, memory, 5, 20)
            if offset == 0:
                check_paths(model, memory, sequences, scores)
            for index, seq, score in zip(chosen.tolist(), sequences[:, 0].cpu().tolist(), scores[:, 0].cpu().tolist()):
                if not np.isfinite(score):
                    raise FloatingPointError('Nonfinite beam score')
                rows.append(dict(coco_id=int(ids[index]), caption=text_from_ids(seq, words), ids=seq, score=float(score)))
            if offset % 200 == 0:
                save(target / 'captions_partial.json', rows)
                print(arm, 'VALID', len(rows), '/1000; frozen model, no train.', flush=True)
    if len(rows) != 1000 or tensor_hash(model.state_dict()) != before:
        raise ValueError('Incomplete captions or changed model tensors')
    save(target / 'captions.json', rows)
    save(target / 'worker.json', dict(complete=True, images=1000, arm=arm, source_checkpoint_sha256=CHECKPOINT_SHA,
        source_version=VERSION, cohort_sha256=cohort['sha256'], captions_sha256=sha(target / 'captions.json'),
        model_tensor_sha256=before, weights_unchanged=True, no_training=True, seconds=time.monotonic() - started,
        mean_words=float(np.mean([len(r['caption'].split()) for r in rows])), source_hashes=cfg['source_hashes']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('config'); run(read(parser.parse_args().config))
