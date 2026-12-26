"""Runtime metadata policy for the reviewed CE43 v3 best8 only."""
REVIEWED_SHA = '1014204eb9b33ca0e3fcd9afadbab10711e18f812535bcbb74f6ed057005dadc'
TRAINING_TORCH = '2.11.0+cu130'
INFERENCE_BUILDS = ('2.11.0+cu128', '2.11.0+cu130')


def bound_runtime_policy(binding, training, current):
    identity = binding['identity']
    expected = (43, 'matched_visual_parallel3_xe10_v1', 8, REVIEWED_SHA, TRAINING_TORCH)
    observed = (identity['seed'], identity['method'], binding['epoch'], binding['sha256'],
                identity['software']['torch'])
    if observed != expected or training != TRAINING_TORCH or current not in INFERENCE_BUILDS:
        raise RuntimeError(
            'Unreviewed CE43 runtime/identity: training=' + str(training) +
            ', inference=' + str(current) + '. Need reviewed CE43 v3 best8 SHA1014204e, '
            'training2.11.0+cu130 and CUDA inference2.11.0+cu128/cu130. '
            'Preserve logs; do not reinstall Torch or bypass checkpoint/beam checks.')
    return dict(training_torch=training, inference_torch=current,
                cuda_wheel_changed=training != current,
                policy='Reviewed CE43 v3 best8 training CUDA130; same publicTorch2.11.0 CUDA128/130 inference only; strictweights and GPU beam-path checks required.',
                bitwise_cross_build_equivalence_established=False,
                reviewed_checkpoint_sha256=REVIEWED_SHA)
