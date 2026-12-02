"""RCA supervision reuses actual M3 Slot MLP partitions; inference architecture unchanged."""
import torch
from torch.nn import functional as F
from csa_patch_model import CSAPatchCaptioner

class RCACaptioner(CSAPatchCaptioner):
    def streams(self,patches,p,return_rca=False):
        if not return_rca:return super().streams(patches,p)
        if patches.ndim!=3 or patches.shape[1:]!=(196,768):raise ValueError('Expected B16 patches')
        valid=torch.ones(patches.shape[:2],dtype=torch.bool,device=patches.device)
        vo,vr=self.core.encode(patches,valid)
        pooled=torch.bmm(p['object_weights'],vo)
        obj=torch.cat((p['object_text'],pooled,p['object_box']),-1)
        rel=torch.cat((p['relation_text'],torch.bmm(p['subject_weights'],vo),torch.bmm(p['target_weights'],vo),p['relation_geometry']),-1)
        memories=(self.object_prompt(vo,obj,p['object_weights'],p['object_valid']),self.relation_prompt(vr,rel,p['subject_weights']+p['target_weights'],p['relation_valid']))
        return memories,self.relative_loss(pooled,p)

    def relative_loss(self,pooled,p):
        w=p['rca_weight']*p['object_valid'][...,None]
        active=w>0
        # Mask values BEFORE projections: arbitrary padded/invalid values cannot affect losses/gradients.
        keep=active.any(-1)
        roi=pooled.masked_fill(~keep[...,None],0)
        positive=p['object_text'].masked_fill(~keep[...,None],0)
        negative=p['rca_negative_text'].masked_fill(~active[...,None],0)
        weight=self.object_prompt.slot[0].weight
        z=F.normalize(F.linear(roi,weight[:,512:1024]),dim=-1,eps=1e-6)
        pos=F.normalize(F.linear(positive,weight[:,:512]),dim=-1,eps=1e-6)
        neg=F.normalize(F.linear(negative,weight[:,:512]),dim=-1,eps=1e-6)
        sp=(z*pos).sum(-1)[...,None];sn=(z[...,None,:]*neg).sum(-1)
        loss=F.softplus((sn-sp)/.1)
        return (loss*w).sum(),w.sum().detach(),(((sp-sn).detach()>0)*w).sum()

    def forward(self,patches,prefix,p,return_rca=False):
        if not return_rca:return super().forward(patches,prefix,p)
        memories,aux=self.streams(patches,p,return_rca=True)
        logits=self.decode(torch.cat(memories,dim=1),prefix)
        return logits,*aux
