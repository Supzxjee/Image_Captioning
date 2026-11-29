"""USER-RUN paired M3 adaptation; one independent arm per GPU, no DDP."""
import argparse
import copy
import hashlib
import os
from pathlib import Path
import time
import numpy as np
from real_bank_data import read,save,sha
from pilot_data import CHECKPOINT_SHA,VERSION,SEED,UPDATES,BATCH,MICRO,validate_cohort


def tensor_hash(state):
    result=hashlib.sha256()
    for name,tensor in sorted(state.items()):
        result.update(name.encode());result.update(str(tensor.dtype).encode())
        result.update(str(tuple(tensor.shape)).encode());result.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return result.hexdigest()


def main(cfg,mode):
    import torch
    from torch import nn
    from torch.nn import functional as F
    from cuda_runtime_guard import check_runtime
    from csa_patch_model import CSAPatchCaptioner
    from full_epoch_data import FullTrain
    from speed_candidate import batch_rows
    from semantic_data import SemanticContext
    from patch_beam import beam_search,check_paths,text_from_ids
    from null_attention import install,collect,usage
    rank=int(os.environ['LOCAL_RANK']);arm=('control','null')[rank]
    if int(os.environ['WORLD_SIZE'])!=2:raise ValueError('Select two GPUs: one independent arm per GPU')
    out=Path(cfg['output']);dest=out/arm;dest.mkdir(exist_ok=True)
    check_runtime(out,rank)
    torch.cuda.set_device(rank);device=torch.device('cuda',rank);torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    started=time.monotonic();deadline=started+cfg['worker_seconds']
    if sha(cfg['checkpoint_root'])!=CHECKPOINT_SHA:raise ValueError('Changed exact v202 checkpoint')
    ck=torch.load(cfg['checkpoint_root'],map_location='cpu',weights_only=False)
    if (ck.get('epoch')!=2 or ck.get('updates')!=7082
            or ck.get('parent_sha256')!='5b8d33fc0b26f2c77ad1cee4a58d3e4a718f13107a2d2bd9a0884c427faed88c'
            or ck.get('source_sha256')!='a51e7ec21be68aa1cda9e0805bd6248add6199914a5c262fce138988066051a5'):
        raise ValueError('Wrong SCST2 export lineage')
    if str(torch.__version__) not in ('2.11.0+cu128','2.11.0+cu130'):
        raise RuntimeError('Unreviewed Torch build: preserve log; do not reinstall automatically')
    words=read(out/'vocabulary.json')
    if len(words)!=10000 or sha(out/'vocabulary.json')!=cfg['vocabulary_sha256']:
        raise ValueError('Changed vocabulary')
    model=CSAPatchCaptioner(len(words),ck['model']['core.nouns'],ck['model']['core.verbs'])
    model.load_state_dict(ck['model'],strict=True)
    original_hash=tensor_hash(model.state_dict())
    if sum(p.numel() for p in model.parameters())!=53183736:raise ValueError('Unexpected parent parameter count')
    model=model.to(device).eval()
    original=copy.deepcopy(model.object_prompt) if mode=='preflight' else None
    install(model,rank==1)
    if tensor_hash({k:v for k,v in model.state_dict().items() if not k.endswith(('null_key','null_bias'))})!=original_hash:
        raise ValueError('Installation changed original model tensors')
    added=sum(p.numel() for n,p in model.named_parameters() if n.endswith(('null_key','null_bias')))
    if added!=1040:raise ValueError('Wrong added parameter count')
    # Fixed eval mode removes stochastic dropout in the frozen host for this local probe.
    model.requires_grad_(False)
    native=[];extra=[]
    for name,p in model.named_parameters():
        if name.startswith(('object_prompt.','relation_prompt.')):
            if name.endswith(('null_key','null_bias')):
                p.requires_grad_(rank==1)
                if rank==1:extra.append(p)
            else:p.requires_grad_(True);native.append(p)
    cohort=validate_cohort(read(out/'cohort.json'))
    if cohort['sha256']!=cfg['cohort_sha256']:raise ValueError('Wrong cohort seal')
    data=FullTrain(cfg['train_roots'])
    sequences=[np.load(Path(r)/'pilot_sequences.npy',mmap_mode='r',allow_pickle=False) for r in cfg['train_roots']]
    validroot=Path(cfg['stage']);context=SemanticContext(validroot)
    patches=np.load(validroot/'patches.npy',mmap_mode='r',allow_pickle=False)
    valid_ids=np.load(validroot/'ids.npy',allow_pickle=False)
    caption_image=np.load(validroot/'caption_image.npy',mmap_mode='r',allow_pickle=False)
    valid_seq=np.load(validroot/'sequences.npy',mmap_mode='r',allow_pickle=False)
    if valid_ids[cohort['valid_rows']].tolist()!=cohort['valid_ids']:
        raise ValueError('VALID row/ID mapping changed')

    def sequence_rows(rows):
        values=[]
        for row in rows:
            part=int(np.searchsorted(data.stops,row,side='right'))
            local=int(row-(data.stops[part-1] if part else 0))
            values.append(np.array(sequences[part][local],np.int64,copy=True))
        seq=torch.from_numpy(np.stack(values)).to(device)
        if not (seq[:,0]==1).all() or ((seq==2).sum(1)!=1).any() or (seq<0).any() or (seq>=len(words)).any():
            raise ValueError('Invalid cached TRAIN target IDs')
        return seq[:,:int((seq!=0).sum(1).max())]

    def loss_for(rows):
        x,p,ids=batch_rows(data,rows,device);seq=sequence_rows(rows)
        logits=model(x,seq[:,:-1],p)
        if not torch.isfinite(logits).all():raise FloatingPointError('Nonfinite CE logits')
        return F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten(),ignore_index=0),ids

    if mode=='preflight':
        module=model.object_prompt;module.null_enabled=True
        v=torch.randn(3,196,512,device=device)
        inputs=torch.randn(3,8,module.slot[0].in_features,device=device)
        support=torch.zeros(3,8,196,device=device);support[0,0,:98]=1;support[0,1,50:120]=1
        support[2,0,:]=1;valid=torch.zeros(3,8,dtype=torch.bool,device=device);valid[:,0]=True;valid[0,1]=True
        module.null_enabled=False
        with torch.no_grad():
            expected=original(v,inputs,support,valid);actual=module(v,inputs,support,valid)
            torch.testing.assert_close(expected,actual,rtol=0,atol=0)
            slots=module.slot(inputs);allowed=support.transpose(1,2).gt(0)&valid[:,None]
            active=allowed.any(-1);safe=allowed.clone();safe[:,:,0]|=~active
            manual,_=module.manual_attention(v,slots,safe,include_null=False)
            baseline=expected-v
            torch.testing.assert_close(manual.masked_fill(~active[...,None],0),baseline,rtol=2e-4,atol=3e-5)
            module.null_enabled=True
            value=module(v,inputs,support,valid)
            torch.testing.assert_close(value[1],v[1],rtol=0,atol=0)
            junk=inputs.clone();junk[~valid]=1000
            torch.testing.assert_close(value,module(v,junk,support,valid),rtol=0,atol=0)
            saved_bias=module.attention.out_proj.bias.clone();saved_null=module.null_bias.clone()
            module.attention.out_proj.bias.fill_(.25);module.null_bias.fill_(10000)
            torch.testing.assert_close(module(v,inputs,support,valid),v,rtol=0,atol=0)
            module.attention.out_proj.bias.copy_(saved_bias);module.null_bias.copy_(saved_null)
        module.null_enabled=rank==1
        loss,ids=loss_for(cohort['train_rows'][:MICRO]);loss.backward()
        gradients={n:float(p.grad.norm()) for n,p in model.named_parameters() if p.requires_grad and p.grad is not None}
        if not gradients or not all(np.isfinite(v) for v in gradients.values()):raise ValueError('Missing/nonfinite gradients')
        if rank==1:
            for branch in ('object_prompt','relation_prompt'):
                # Relation coverage in the first8 may be zero; object key/bias must be active.
                if branch=='object_prompt' and not all(gradients.get(branch+'.'+suffix,0)>0 for suffix in ('null_key','null_bias')):
                    raise ValueError('Null object key/bias receives no real-data gradient')
        if not any(gradients.get(n,0)>0 for n,_ in model.named_parameters() if n.startswith('object_prompt.slot.')):
            raise ValueError('Existing M3 slot projection receives no gradient')
        if any(p.grad is not None for p in model.parameters() if not p.requires_grad):raise ValueError('Frozen parameter gradient')
        save(dest/'preflight.json',dict(passed=True,arm=arm,checkpoint_sha256=CHECKPOINT_SHA,
             original_tensor_sha256=original_hash,added_parameters=added,loss=float(loss.detach()),
             gradients=gradients,empty_identity=True,padded_invariance=True,null_off_native_exact=True,
             real_only_attention_matches_native=True,projected_null_and_output_bias_zero=True,
             source_hashes=cfg['source_hashes'],torch=str(torch.__version__),numpy=np.__version__))
        return

    guards=[read(out/name/'preflight.json') for name in ('control','null')]
    if not all(g['passed'] and g['checkpoint_sha256']==CHECKPOINT_SHA and g['source_hashes']==cfg['source_hashes'] for g in guards):
        raise ValueError('Missing or stale paired preflight')
    if guards[0]['original_tensor_sha256']!=guards[1]['original_tensor_sha256']:
        raise ValueError('Different arm initial original weights')
    frozen_names={n for n in model.state_dict() if not n.startswith(('object_prompt.','relation_prompt.'))}
    frozen_before=tensor_hash({n:p for n,p in model.state_dict().items() if n in frozen_names})

    def evaluate(label):
        collect(model,rank==1);rows=[];nll=0.;tokens=0
        target=dest/label;target.mkdir(exist_ok=True)
        with torch.inference_mode():
            indices=cohort['valid_rows']
            for offset in range(0,len(indices),MICRO):
                if time.monotonic()>deadline-30:raise TimeoutError('VALID decode cap; keep saved inputs/weights')
                chosen=np.asarray(indices[offset:offset+MICRO]);x=torch.from_numpy(np.array(patches[chosen],np.float32,copy=True)).to(device)
                memory=model.encode(x,context.images(chosen,device));seq,scores=beam_search(model,memory,5,20)
                if offset==0:check_paths(model,memory,seq,scores)
                for i,s,score in zip(chosen.tolist(),seq[:,0].cpu().tolist(),scores[:,0].cpu().tolist()):
                    rows.append(dict(coco_id=int(valid_ids[i]),caption=text_from_ids(s,words),ids=s,score=float(score)))
                if offset%200==0:
                    save(target/'captions_partial.json',rows)
                    print(arm,label,'VALID',len(rows),'/1000',flush=True)
            save(target/'captions.json',rows);save(target/'null_usage.json',usage(model))
            collect(model,False)
            events=np.flatnonzero(np.isin(caption_image,np.asarray(indices)))
            for offset in range(0,len(events),16):
                if time.monotonic()>deadline-20:raise TimeoutError('VALID NLL cap; captions saved')
                event=events[offset:offset+16];chosen=caption_image[event]
                seq=torch.from_numpy(np.array(valid_seq[event],np.int64,copy=True)).to(device)
                seq=seq[:,:int((seq!=0).sum(1).max())]
                x=torch.from_numpy(np.array(patches[chosen],np.float32,copy=True)).to(device)
                logits=model(x,seq[:,:-1],context.images(chosen,device))
                nll+=float(F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten(),ignore_index=0,reduction='sum'))
                tokens+=int((seq[:,1:]!=0).sum())
        save(target/'worker.json',dict(complete=True,images=len(rows),NLL=nll/tokens,NLL_sum=nll,NLL_tokens=tokens,
             captions_sha256=sha(target/'captions.json'),cohort_sha256=cohort['sha256'],arm=arm,
             source_version=VERSION,source_checkpoint_sha256=CHECKPOINT_SHA,
             model_tensor_sha256=tensor_hash(model.state_dict()),mean_words=float(np.mean([len(r['caption'].split()) for r in rows]))))

    evaluate('before')
    groups=[dict(params=native,lr=4e-6)]
    if extra:groups.append(dict(params=extra,lr=1e-3))
    optimizer=torch.optim.Adam(groups,betas=(.9,.99),eps=1e-8)
    # Reset RNG independently in each arm AFTER all guards/initial evaluations.
    torch.manual_seed(SEED);torch.cuda.manual_seed_all(SEED)
    curve=[]

    def checkpoint(step):
        path=dest/'checkpoint.bin';temporary=dest/'checkpoint.tmp'
        torch.save(dict(model=model.state_dict(),optimizer=optimizer.state_dict(),updates=step,arm=arm,
             source_version=VERSION,source_checkpoint_sha256=CHECKPOINT_SHA,cohort_sha256=cohort['sha256'],
             torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(device),
             numpy_rng=np.random.get_state(),source_hashes=cfg['source_hashes']),temporary)
        temporary.replace(path)
        save(dest/'checkpoint_receipt.json',dict(updates=step,arm=arm,sha256=sha(path),complete=step==UPDATES,
             cohort_sha256=cohort['sha256'],source_checkpoint_sha256=CHECKPOINT_SHA,source_hashes=cfg['source_hashes']))

    for step in range(UPDATES):
        if time.monotonic()>deadline-cfg['evaluation_reserve_seconds']:
            checkpoint(step);raise TimeoutError('Adaptation stopped at cap; preserve partial, no endpoint evaluation')
        optimizer.zero_grad(set_to_none=True);loss_sum=0.;seen=[]
        for chunk in range(BATCH//MICRO):
            start=step*BATCH+chunk*MICRO
            loss,ids=loss_for(cohort['train_rows'][start:start+MICRO])
            (loss/(BATCH//MICRO)).backward();loss_sum+=float(loss.detach())/(BATCH//MICRO);seen.extend(ids)
        if seen!=cohort['train_ids'][step*BATCH:(step+1)*BATCH]:raise ValueError('Changed paired TRAIN ID order')
        for name,p in model.named_parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():raise FloatingPointError('Nonfinite gradient '+name)
        optimizer.step()
        if (step+1)%25==0:
            curve.append(dict(updates=step+1,CE=loss_sum,seconds=time.monotonic()-started))
            save(dest/'training.json',curve);print(arm,'CE pilot',step+1,'/500',loss_sum,flush=True)
        if (step+1)%100==0:checkpoint(step+1)
    checkpoint(UPDATES)
    frozen_after=tensor_hash({n:p for n,p in model.state_dict().items() if n in frozen_names})
    if frozen_before!=frozen_after:raise ValueError('Frozen host weights changed')
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('Nonfinite endpoint weights')
    evaluate('after')
    save(dest/'complete.json',dict(complete=True,arm=arm,updates=UPDATES,train_image_events=UPDATES*BATCH,
         cohort_sha256=cohort['sha256'],frozen_before=frozen_before,frozen_after=frozen_after,
         original_tensor_sha256=original_hash,added_parameters=added,
         trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
         seconds=time.monotonic()-started,torch=str(torch.__version__),numpy=np.__version__,
         recipe='M3-only local CE adaptation from SCST2; each arm batch32, eval-mode frozen host; no DDP/SCST/rerank/TEST'))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','run']);parser.add_argument('config')
    args=parser.parse_args();main(read(args.config),args.mode)
