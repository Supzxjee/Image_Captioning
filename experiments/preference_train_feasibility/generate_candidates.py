"""USER-RUN only: frozen v202, two independent GPU shards, no optimizer/DDP."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
from audit_common import WEIGHT_SHA, VERSION, VOCAB_SHA, SEED, N, digest, read, save, sha, token_length


def tensor_hash(state):
    h = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        h.update(name.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def run(cfg):
    import torch
    from csa_patch_model import CSAPatchCaptioner
    from full_epoch_data import FullTrain
    from patch_beam import beam_search, check_paths, text_from_ids
    rank = int(os.environ['LOCAL_RANK'])
    if int(os.environ['WORLD_SIZE']) != 2 or rank not in (0,1): raise ValueError('Need two independent GPU shards')
    torch.cuda.set_device(rank); device = torch.device('cuda',rank); torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True); torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED)
    if str(torch.__version__) not in ('2.11.0+cu128','2.11.0+cu130'):
        raise RuntimeError('Unreviewed Torch build; no blind reinstall')
    out = Path(cfg['output']); cohort = read(out/'cohort.json')
    if digest({k:v for k,v in cohort.items() if k != 'sha256'}) != cohort['sha256']:
        raise ValueError('Changed cohort')
    lock = read(out/'generation_lock.json')
    if lock['cohort_sha256'] != cohort['sha256'] or lock['source_hashes'] != cfg['source_hashes']:
        raise ValueError('Changed generation lock')
    if sha(cfg['checkpoint_root']) != WEIGHT_SHA: raise ValueError('Wrong exact v202 checkpoint')
    ck = torch.load(cfg['checkpoint_root'], map_location='cpu', weights_only=False)
    if (ck.get('epoch') != 2 or ck.get('updates') != 7082
            or ck.get('parent_sha256') != '5b8d33fc0b26f2c77ad1cee4a58d3e4a718f13107a2d2bd9a0884c427faed88c'
            or ck.get('source_sha256') != 'a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'):
        raise ValueError('Wrong v202 lineage')
    words = read(out/'vocabulary.json')
    if sha(out/'vocabulary.json') != VOCAB_SHA or len(words) != 10000: raise ValueError('Changed vocab')
    model = CSAPatchCaptioner(len(words), ck['model']['core.nouns'], ck['model']['core.verbs'])
    model.load_state_dict(ck['model'], strict=True); model.requires_grad_(False)
    if sum(p.numel() for p in model.parameters()) != 53183736: raise ValueError('Changed architecture')
    before = tensor_hash(model.state_dict()); model = model.to(device).eval()
    data = FullTrain(cfg['train_roots']); targets = list(range(rank,N,2)); started = time.monotonic()
    path = out/f'candidates_rank{rank}.jsonl'
    with path.open('x',encoding='utf-8') as stream, torch.inference_mode():
        count = 0
        for start in range(0,len(targets),4):
            if time.monotonic()-started > cfg['worker_seconds']-30: raise TimeoutError('Keep partial candidates; no retry')
            selected = targets[start:start+4]; rows = [cohort['train_rows'][j] for j in selected]
            x, prompt, identities = data.batch(rows,device)
            if identities != [cohort['ids'][j] for j in selected]: raise ValueError('Wrong patch/prompt/ID join')
            memory = model.encode(x,prompt); sequences,scores = beam_search(model,memory,5,20)
            if start == 0: check_paths(model,memory,sequences,scores)
            for identity,seqs,logps in zip(identities,sequences.cpu().tolist(),scores.cpu().tolist()):
                candidates = []
                for beam,(seq,logp) in enumerate(zip(seqs,logps,strict=True)):
                    length,truncated = token_length(seq)
                    candidates.append(dict(beam_rank=beam,caption=text_from_ids(seq,words),token_ids=seq,
                         logprob_sum=float(logp),length=length,truncated=truncated))
                stream.write(json.dumps(dict(image_id=identity,candidates=candidates),allow_nan=False)+'\n')
            stream.flush(); count += len(selected)
            if start%100 == 0: print('GPU',rank,'TRAIN',count,'/',len(targets),'; 5 beams each; frozen.',flush=True)
    if count != 2500 or tensor_hash(model.state_dict()) != before: raise ValueError('Incomplete or changed model')
    save(out/f'worker_rank{rank}.json',dict(complete=True,images=count,source_version=VERSION,
         checkpoint_sha256=WEIGHT_SHA,cohort_sha256=cohort['sha256'],source_hashes=cfg['source_hashes'],
         candidates_sha256=sha(path),model_tensor_sha256=before,training=False,weights_unchanged=True,
         seconds=time.monotonic()-started,torch=str(torch.__version__),device=torch.cuda.get_device_name(rank)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('config'); run(read(p.parse_args().config))
