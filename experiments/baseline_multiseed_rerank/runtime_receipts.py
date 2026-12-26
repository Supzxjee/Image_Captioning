"""Record sealed payload and bound runtime identities without loading models."""
import hashlib
import json
from pathlib import Path


def write_binding_receipts(source, preserved, binding, embedded_sha256):
    roots = [Path(source), Path(preserved)]
    generated = {
        'CE_BINDING.json': json.dumps(binding, indent=2),
        'REPLAY_RECEIPTS.json': json.dumps(dict(checkpoint_sha256=binding['sha256']), indent=2),
    }
    for root in roots:
        for name, content in generated.items():
            (root / name).write_bytes(content.encode('utf-8'))
    runtime = {}
    for name in sorted(set(embedded_sha256) | set(generated)):
        digests = [hashlib.sha256((root / name).read_bytes()).hexdigest() for root in roots]
        if digests[0] != digests[1]:
            raise ValueError('Runtime/preserved source mismatch: ' + name)
        if name not in generated and digests[0] != embedded_sha256[name]:
            raise ValueError('Changed sealed executable or input: ' + name)
        runtime[name] = digests[0]
    receipt = dict(
        schema='baseline_ce_bound_runtime_v1',
        embedded_sha256=embedded_sha256,
        runtime_sha256=runtime,
        generated_files=sorted(generated),
        checkpoint_sha256=binding['sha256'],
        seed=binding['identity']['seed'],
        CE_epoch=binding['epoch'],
        CE_source=binding['version'],
        preserved_source_matches_runtime=True,
    )
    (roots[1].parent / 'runtime_source_receipt.json').write_bytes(
        json.dumps(receipt, indent=2).encode('utf-8'))
    return receipt
