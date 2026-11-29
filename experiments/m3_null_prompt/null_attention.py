"""USER-RUN M3 experiment. Import only in the Kaggle worker, never on host."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from semantic_patch_model import PromptMemory


class OptionalPromptMemory(PromptMemory):
    def manual_attention(self, visual, slots, allowed, include_null=True):
        a = self.attention
        b, n, d = visual.shape
        h, k = a.num_heads, slots.shape[1]
        width = d // h
        weights = a.in_proj_weight.chunk(3)
        biases = a.in_proj_bias.chunk(3)
        q = F.linear(visual, weights[0], biases[0]).view(b,n,h,width).transpose(1,2)
        key = F.linear(slots, weights[1], biases[1]).view(b,k,h,width).transpose(1,2)
        value = F.linear(slots, weights[2], biases[2]).view(b,k,h,width).transpose(1,2)
        logits = (q @ key.transpose(-1,-2)) / math.sqrt(width)
        logits = logits.masked_fill(~allowed[:,None], -torch.inf)
        if include_null:
            # This key is already projected. Its value is EXACTLY zero after projection.
            null = (q * self.null_key[None,:,None]).sum(-1,keepdim=True)/math.sqrt(width)
            null = null + self.null_bias[None,:,None,None]
            probability = torch.cat((logits, null), -1).softmax(-1)
            real, mass = probability[...,:-1], probability[...,-1]
        else:
            real = logits.softmax(-1)
            mass = torch.zeros_like(real[...,0])
        joined = (real @ value).transpose(1,2).reshape(b,n,d)
        delta = F.linear(joined, a.out_proj.weight, None)
        # A projected zero value alone would leave the original output bias alive.
        delta = delta + (1-mass.mean(1))[...,None]*a.out_proj.bias
        return delta, mass.mean(1)

    def forward(self, visual, slot_inputs, support, valid):
        if not self.null_enabled:
            return super().forward(visual, slot_inputs, support, valid)
        slots = self.slot(slot_inputs)
        allowed = support.transpose(1,2).gt(0) & valid[:,None,:]
        active = allowed.any(-1)
        delta, mass = self.manual_attention(visual, slots, allowed)
        delta = delta.masked_fill(~active[...,None], 0)
        if self.collect_usage:
            links = allowed.sum(-1)
            for name, selected in (('active',active),('singleton',links==1),('multiple',links>1)):
                count = int(selected.sum())
                if count:
                    v = mass[selected].detach()
                    previous = self.usage.setdefault(name,dict(count=0,null_mass_sum=0.,above_point9=0))
                    previous['count'] += count
                    previous['null_mass_sum'] += float(v.sum())
                    previous['above_point9'] += int((v>.9).sum())
        return visual + delta


def install(model, enabled):
    for name in ('object_prompt','relation_prompt'):
        module = getattr(model,name)
        if type(module) is not PromptMemory:
            raise ValueError('Expected the audited patch PromptMemory, not ROI-index adapter')
        a = module.attention
        if (a.embed_dim!=512 or a.num_heads!=8 or a.dropout!=0 or not a.batch_first
                or a.bias_k is not None or a.bias_v is not None or a.add_zero_attn):
            raise ValueError('Unexpected parent M3 attention configuration')
        module.__class__ = OptionalPromptMemory
        module.register_parameter('null_key',nn.Parameter(torch.zeros(8,64,device=a.in_proj_weight.device)))
        module.register_parameter('null_bias',nn.Parameter(torch.full((8,),-4.,device=a.in_proj_weight.device)))
        module.null_enabled = bool(enabled)
        module.collect_usage = False
        module.usage = {}
    return model


def collect(model, enabled):
    for name in ('object_prompt','relation_prompt'):
        module = getattr(model,name)
        module.collect_usage = enabled
        module.usage = {}


def usage(model):
    return {name:getattr(model,name).usage for name in ('object_prompt','relation_prompt')}
