"""Pre-flight check of the stage-8 models (no training). Prints STAGE-8 CHECK PASSED.
1. The CNOT-free circuit matches a single-qubit reference and output i depends on input i only (NumPy backend).
2. Every stage-8 model builds on the shared-initialization path: all common layers equal those of g_q / p_q of the same seed.
3. g_q0_fast and p_q0 start from exactly the circuit angles of g_q / p_q; g_cl_res, g_tr_res, g_clfrz start from the block of
   g_cl / g_tr of the same seed; g_clfrz has no trainable block weights; the residual models contain the residual layer.
4. A forward pass gives finite outputs of the right shape."""
import numpy as np
import tensorflow as tf
import qseg2
import qseg2_stage3 as S3
import qseg2_stage4 as S4
import qseg2_stage8
from qseg.quantum_sim import NumpyOps

qseg2_stage8.patch()
ops = NumpyOps(); rng = np.random.default_rng(0)
w = rng.uniform(0, 2 * np.pi, (2, 4, 3)); xs = rng.uniform(-1, 1, (6, 4))
y = qseg2_stage8.circuit_expvals_noent(xs, w, ops)
x2 = xs.copy(); x2[:, 2] += 0.3
d = np.abs(qseg2_stage8.circuit_expvals_noent(x2, w, ops) - y).max(0)
assert d[2] > 1e-3 and np.all(d[[0, 1, 3]] < 1e-12), d


def single(xi, wl):
    th = xi * np.pi / 2; psi = np.array([np.cos(th / 2), np.sin(th / 2)], complex)
    for phi, t, om in wl:
        c, s = np.cos(t / 2), np.sin(t / 2); a, b = (phi + om) / 2, (phi - om) / 2
        psi = np.array([[np.exp(-1j * a) * c, -np.exp(1j * b) * s], [np.exp(-1j * b) * s, np.exp(1j * a) * c]]) @ psi
    p = np.abs(psi) ** 2; return p[0] - p[1]


ref = np.array([[single(xs[k, i], w[:, i, :]) for i in range(4)] for k in range(len(xs))])
assert np.abs(ref - y).max() < 1e-12
print('CNOT-free circuit: matches the single-qubit reference; output i depends on input i only')

shape = (256, 256, 1); x = rng.random((2, 256, 256, 1)).astype(np.float32)


def base(name, seed):
    tf.keras.backend.clear_session(); qseg2.set_seeds(seed)
    return S3._base_build(name, shape, 4, 2)


for seed in (0, 5):
    for name in qseg2_stage8.NEW8:
        tf.keras.backend.clear_session(); qseg2.set_seeds(seed); S3.INIT_SEED = seed
        m = qseg2.build_p2_model(name, shape, 4, 2)
        rec = dict(S3.INIT_RECORD)
        assert rec.get('shared_identical') and rec.get('copied_layers'), (name, seed, rec.get('max_diff_after_copy'))
        k = S4.scale_of(name)
        out = m(x).numpy()
        assert out.shape[:3] == (2, 256, 256) and np.isfinite(out).all(), name
        W = {l.name: l.get_weights() for l in m.layers if l.name in ('quantum_circuit', 'classical_replacement', 'trig_replacement')}
        frozen_ok = name != 'g_clfrz' or not m.get_layer('classical_replacement').trainable_weights
        has_res = any(l.name == 'slot_residual' for l in m.layers)
        n_par = m.count_params(); S3.INIT_SEED = None; del m
        if name in ('g_q0_fast', 'p_q0', 'g_q_fast_res'):
            ref_w = base(name[:2] + 'q', seed).get_layer('quantum_circuit').get_weights()[0]
            assert np.allclose(W['quantum_circuit'][0] * k, ref_w, atol=1e-6), (name, 'circuit angles')
        if name in ('g_cl_res', 'g_clfrz'):
            ref_w = base('g_cl', seed).get_layer('classical_replacement').get_weights()
            assert all(np.allclose(a, b) for a, b in zip(W['classical_replacement'], ref_w)), name
        if name == 'g_tr_res':
            ref_w = base('g_tr', seed).get_layer('trig_replacement').get_weights()
            assert all(np.allclose(a, b) for a, b in zip(W['trig_replacement'], ref_w)), name
        assert frozen_ok, name
        assert has_res == name.endswith('_res'), name
        print('seed', seed, name, 'ok:', n_par, 'weights, slot scale', k, '| copied layers', len(rec['copied_layers']))
print('STAGE-8 CHECK PASSED')
