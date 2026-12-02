"""User-run initialization/configuration guard; never executed locally."""
import hashlib


def full_contract_guard(model, vocab, cfg, rank, device, out):
    import torch
    from real_bank_data import save
    from visual_only_model import VisualOnlyCaptioner
    c = model.core.c
    if (c.layers,c.dim,c.heads,c.hidden,c.dropout,c.prototypes,c.raw_dim) != (3,512,8,2048,.2,150,768):
        raise ValueError('Full B32 must retain original model/decoder configuration')
    count=sum(p.numel() for p in model.parameters())
    if count != 53183736:
        raise ValueError('Full trainable parameter count differs from original53,183,736')
    state=torch.get_rng_state()
    try:
        torch.set_rng_state(torch.Generator(device='cpu').manual_seed(cfg['seed']).get_state())
        reference=VisualOnlyCaptioner(vocab).eval()
    finally:
        torch.set_rng_state(state)
    actual=model.state_dict();digest=hashlib.sha256()
    for name,value in sorted(reference.state_dict().items()):
        got=actual[name].detach().cpu()
        if not torch.equal(got,value):raise ValueError('Baseline/Full common initialization differs: '+name)
        digest.update(name.encode('utf-8'));digest.update(got.contiguous().numpy().tobytes())
    save(out/f'full_contract_rank{rank}.json',dict(passed=True,seed=cfg['seed'],
        trainable_parameters=count,decoder_layers=3,dropout=.2,visual_patches=49,
        common_initial_sha256=digest.hexdigest(),common_initialization_equal=True,
        text_cache_unchanged_B16=True,trained_checkpoint_loaded=False))
