"""USER-RUN only: fvcore profile of cached-feature captioners, not beam decoding."""
from collections import Counter
import hashlib,json,math,sys
from pathlib import Path

def attention_macs(q,k,v):
    assert len(q)==len(k)==len(v) and len(q)>=3
    assert q[:-2]==k[:-2]==v[:-2] and q[-1]==k[-1] and k[-2]==v[-2]
    return math.prod(q[:-2])*q[-2]*k[-2]*(q[-1]+v[-1])

def main(config_path):
    import torch
    from fvcore.nn import FlopCountAnalysis
    from fvcore.nn.jit_handles import get_shape
    from csa_patch_model import CSAPatchCaptioner
    from visual_only_model import VisualOnlyCaptioner
    from bank_only_model import BankOnlyCaptioner
    cfg=json.loads(Path(config_path).read_text());out=Path(cfg['output']);out.mkdir(exist_ok=True)
    if hasattr(torch.backends,'mha'):torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(2);torch.manual_seed(42)
    inputs=torch.randn(1,196,768)
    prefix=torch.full((1,20),4,dtype=torch.long);prefix[:,0]=1
    noun=torch.randn(5269,512);verb=torch.randn(1594,512)
    def support(n):return torch.full((1,n,196),1/196)
    prompts=dict(object_text=torch.randn(1,8,512),object_box=torch.rand(1,8,4),
        object_weights=support(8),object_valid=torch.ones(1,8,dtype=torch.bool),
        relation_text=torch.randn(1,3,512),relation_geometry=torch.rand(1,3,8),
        subject_weights=support(3),target_weights=support(3),relation_valid=torch.ones(1,3,dtype=torch.bool))
    result=dict(scope='one image, cached B16 patches; prefix length20, teacher-forced forward',
        excludes=['CLIP image/text encoders','UPT','YOLO','reranker','beam-search loop',
                  'elementwise/transcendental ops ignored by fvcore'],
        convention='fvcore: one fused multiply-add counts as one FLOP; NOT 2x MAC convention',
        synthetic_inputs=True,checkpoint_loaded=False,training=False,device='cpu',
        banks_shape=[[5269,512],[1594,512]],patch_shape=[1,196,768],prefix_shape=[1,20],
        valid_slots={'objects':8,'relations':3},torch_version=torch.__version__,rows=[])
    def sdpa(values,outputs):
        return Counter({'scaled_dot_product_attention':attention_macs(*(get_shape(x) for x in values[:3]))})
    def norm(values,outputs):
        return Counter({'vector_norm':2*math.prod(get_shape(values[0]))})
    specs=[('Baseline',lambda:VisualOnlyCaptioner(10000),29553424),
           ('M2',lambda:BankOnlyCaptioner(10000,noun,verb),49239288),
           ('Full',lambda:CSAPatchCaptioner(10000,noun,verb),53183736)]
    for label,create,expected in specs:
        model=create().eval()
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad)
        if parameters!=expected:raise ValueError('Architecture parameter count differs: '+label)
        with torch.no_grad():
            counter=FlopCountAnalysis(model,(inputs,prefix,prompts))
            counter.set_op_handle('aten::scaled_dot_product_attention',sdpa,
                                  'aten::linalg_vector_norm',norm)
            # Boolean masking and elementwise/transcendental ops are outside the stated fvcore count.
            for op in ['isfinite','all','any','triu','gt','eq','ne','logical_not',
                       'sigmoid','softmax','exp','sin','cos']:
                counter.set_op_handle('aten::'+op,None)
            total=counter.total();unsupported=dict(counter.unsupported_ops())
            row=dict(model=label,trainable_parameters=parameters,
                     GFLOPs_fvcore=total/1e9 if not unsupported else None,
                     supported_GFLOPs_partial=total/1e9,by_operator=dict(counter.by_operator()),
                     unsupported_ops=unsupported,complete_within_stated_counting_scope=not unsupported)
        result['rows'].append(row)
        (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
        print(label,parameters,'GFLOPs:',row['GFLOPs_fvcore'],'unsupported:',unsupported,flush=True)
        del counter,model
    result['complete']=all(r['complete_within_stated_counting_scope'] for r in result['rows'])
    (out/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print('Use values only with stated fvcore convention/scope; no beam or end-to-end latency measured.',flush=True)

if __name__=='__main__':main(sys.argv[1])
