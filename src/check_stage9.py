"""Pre-flight check of the stage-9 models (no training). Prints STAGE-9 CHECK PASSED.
1. g_mlp_fast and g_cl_fast build on the shared-initialization path: all common layers equal those of g_q of the same seed.
2. Their blocks start from the effective initial values of g_mlp / g_cl of the same seed (stored values x 100).
3. The slot learning-rate factor is 100, and a forward pass gives finite outputs of the right shape."""
import numpy as np
import tensorflow as tf
import qseg2
import qseg2_stage3 as S3
import qseg2_stage4 as S4
import qseg2_stage9

qseg2_stage9.patch()
shape = (256, 256, 1); x = np.random.default_rng(0).random((2, 256, 256, 1)).astype(np.float32)


def runner_build(name, seed):
    """As p2_run_stage9: seeds set, INIT_SEED set for shared-initialization models."""
    tf.keras.backend.clear_session(); qseg2.set_seeds(seed)
    S3.INIT_SEED = seed if (name in S4.NEW or name in S3.NEEDS_SHARED_INIT) else None
    m = qseg2.build_p2_model(name, shape, 4, 2); rec = dict(S3.INIT_RECORD); S3.INIT_SEED = None
    return m, rec


for seed in (5, 9):
    ref = {}
    for name in ('g_mlp', 'g_cl'):
        m, _ = runner_build(name, seed)
        ref[name] = {l.name: [w.copy() for w in l.get_weights()] for l in m.layers if l.name in ('mlp_hidden', 'classical_replacement')}
        del m
    for name, src in (('g_mlp_fast', 'g_mlp'), ('g_cl_fast', 'g_cl')):
        m, rec = runner_build(name, seed)
        assert rec.get('shared_identical') and rec.get('copied_layers'), (name, seed, rec.get('max_diff_after_copy'))
        k = S4.scale_of(name); assert k == 100.0, (name, k)
        for ln, w0 in ref[src].items():
            w = m.get_layer(ln).get_weights()
            assert all(np.allclose(a * k, b, rtol=1e-5, atol=1e-7) for a, b in zip(w, w0)), (name, ln, 'initial block values')
        out = m(x).numpy()
        assert out.shape[:3] == (2, 256, 256) and np.isfinite(out).all(), name
        print('seed', seed, name, 'ok:', m.count_params(), 'weights, slot scale', k, '| copied layers', len(rec['copied_layers']))
        del m
print('STAGE-9 CHECK PASSED')
