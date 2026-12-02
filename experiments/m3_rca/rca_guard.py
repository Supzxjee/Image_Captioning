"""USER-RUN CUDA guards, never imported by local verification."""
import copy
from pathlib import Path
import numpy as np
from real_bank_data import save
from full_runtime import tensor_digest
from full_data import CaptionBatches
from csa_full_data import order_for_epoch
from csa_sharing_data import local_events
from gradient_agreement import gradient_agreement
from rca_pairs import RCAContext

def guard(cfg,model,wrapped,data,words,rank,device,out,accelerator):
    import torch
    import torch.distributed as dist
    from torch.nn import functional as F
    from csa_patch_model import CSAPatchCaptioner
    initial=tensor_digest(model);model.eval();context=RCAContext(cfg['stage'])
    if sum(p.numel() for p in model.parameters())!=53183736:raise ValueError('RCA changed architecture/parameter count')
    def inputs(events):
        ds=CaptionBatches(cfg['stage'],events);x,seq,ev=ds[0];ds.reader.close()
        return torch.from_numpy(x).to(device),torch.from_numpy(seq).to(device),context.training(data,ev,device)
    # Actual shared weights must receive RCA gradients, with no added module/state keys.
    eligible=np.flatnonzero((context.weight>0).any((1,2)))
    if not len(eligible):raise ValueError('No eligible TRAIN pairs')
    event=int(np.flatnonzero(data['caption_image']==eligible[0])[0]);x,seq,p=inputs(np.array([event]))
    base=copy.deepcopy(model);base.__class__=CSAPatchCaptioner
    if set(base.state_dict())!=set(model.state_dict()):raise ValueError('RCA state keys differ')
    with torch.no_grad():
        original=base(x,seq[:,:-1],p);plain=model(x,seq[:,:-1],p)
        joint=model(x,seq[:,:-1],p,return_rca=True)
        torch.testing.assert_close(original,plain,rtol=0,atol=0)
        torch.testing.assert_close(original,joint[0],rtol=0,atol=0)
        clean=context.images(data['caption_image'][[event]],device)
        torch.testing.assert_close(original,model(x,seq[:,:-1],clean),rtol=0,atol=0)
    del base,original,plain,joint,clean
    logits,aux,count,correct=model(x,seq[:,:-1],p,return_rca=True)
    grad=torch.autograd.grad(aux/count,model.object_prompt.slot[0].weight)[0]
    if not torch.isfinite(grad).all() or not grad[:,:512].norm()>0 or not grad[:,512:1024].norm()>0:raise ValueError('RCA disconnected from actual M3 text/ROI projections')
    # Empty and padded slots: NaNs placed only in inactive values must not leak.
    pooled=torch.randn((1,8,512),device=device)
    q={k:v.clone() for k,v in p.items()};q['rca_weight'].zero_()
    q['object_text'].fill_(float('nan'));q['rca_negative_text'].fill_(float('nan'));pooled.fill_(float('nan'))
    empty=model.relative_loss(pooled,q)
    if any(not torch.isfinite(v) for v in empty) or float(empty[0])!=0 or float(empty[1])!=0:raise ValueError('Empty/padded RCA failure')
    del x,seq,p,logits,aux,count,correct,grad,pooled,q,empty
    order=order_for_epoch(data,1,cfg['seed']);reports=[]
    for label,events in [('first32',order[:32]),('tail27',order[-27:])]:
        tokens=int((data['sequences'][events,1:]!=0).sum())
        images=data['caption_image'][events];den=float(context.weight[images].sum(dtype=np.float64));ref_grads=None;reference_value=None
        if rank==0:
            reference=copy.deepcopy(model).eval();reference_value=0.
            for rr in (0,1):
                xx,ss,pp=inputs(local_events(events,rr));ll,aa,ww,_=reference(xx,ss[:,:-1],pp,return_rca=True)
                ce=F.cross_entropy(ll.flatten(0,1),ss[:,1:].flatten(),ignore_index=0,reduction='sum')
                loss=ce/tokens+cfg['rca_lambda']*aa/max(den,1e-12)
                loss.backward();reference_value+=float(loss.detach())
                del xx,ss,pp,ll,aa,ww,ce,loss
            ref_grads={n:v.grad.detach().cpu().clone() for n,v in reference.named_parameters()};del reference
        ev=local_events(events,rank);x,seq,p=inputs(ev);wrapped.zero_grad(set_to_none=True)
        logits,aux,weight,_=wrapped(x,seq[:,:-1],p,return_rca=True)
        ce=F.cross_entropy(logits.flatten(0,1),seq[:,1:].flatten(),ignore_index=0,reduction='sum')
        global_weight=weight.clone().double();dist.all_reduce(global_weight)
        if abs(float(global_weight)-den)>1e-4:raise ValueError('Wrong global RCA weight')
        loss=ce*(2/tokens)+cfg['rca_lambda']*aux*(2/max(float(global_weight),1e-12))
        accelerator.backward(loss)
        value=loss.detach().double()/2;dist.all_reduce(value);error=[None];diagnostics={}
        if rank==0:
            try:
                if abs(float(value)-reference_value)>1e-4:raise ValueError('Joint objective reference differs')
                for name,v in model.named_parameters():
                    if v.grad is None or not torch.isfinite(v.grad).all():raise ValueError('Missing/nonfinite joint gradient '+name)
                    diagnostics[name]=gradient_agreement(v.grad.detach().cpu().numpy(),ref_grads[name].numpy())
                failed=[n for n,d in diagnostics.items() if not d['passed']]
                if failed:raise ValueError('Joint gradient parity '+','.join(failed))
            except BaseException as exc:error[0]=str(exc)
            reports.append(dict(case=label,passed=error[0] is None,error=error[0],global_tokens=tokens,global_pair_weight=den,objective=float(value),reference=reference_value,gradient_diagnostics=diagnostics))
            save(out/'rca_joint_parity.json',reports)
        dist.broadcast_object_list(error,src=0)
        if error[0]:raise ValueError(error[0])
        del x,seq,p,logits,aux,weight,ce,loss,ref_grads
    wrapped.zero_grad(set_to_none=True)
    if tensor_digest(model)!=initial:raise ValueError('RCA guards changed initialization')
    save(out/f'rca_guard_rank{rank}.json',dict(passed=True,parameters=53183736,shared_projection_gradient=True,empty_nan_padding=True,inference_exact=True,initial_tensor_sha256=initial))
