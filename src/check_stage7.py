"""Pre-flight check of the stage-7 models (no training). g_trb builds, starts from exactly the initial weights of g_tr of the same
seed (b = 0), and gives the same output at initialization; every other stage-7 model builds. Prints STAGE-7 CHECK PASSED."""
import numpy as np
import tensorflow as tf
import qseg2
import qseg2_stage7

qseg2_stage7.patch()
x = np.random.default_rng(0).random((2, 256, 256, 1)).astype(np.float32)
for seed in (0, 3):
    tf.keras.backend.clear_session(); qseg2.set_seeds(seed)
    a = qseg2.build_p2_model('g_tr', (256, 256, 1), 4, 2); wa = a.get_weights(); ya = a(x).numpy()
    tf.keras.backend.clear_session(); qseg2.set_seeds(seed)
    b = qseg2.build_p2_model('g_trb', (256, 256, 1), 4, 2)
    lb = b.get_layer('trig_replacement').b
    bias = lb.numpy()
    wb = [w for w, v in zip(b.get_weights(), b.weights) if v is not lb]
    assert float(np.abs(bias).max()) == 0.0, 'b is not zero'
    assert len(wa) == len(wb) and all(np.array_equal(p, q) for p, q in zip(wa, wb)), f'seed {seed}: initial weights differ'
    yb = b(x).numpy()
    assert np.array_equal(ya, yb), f'seed {seed}: outputs differ at initialization'
    print('seed', seed, 'g_trb starts from g_tr: weights and outputs identical;', b.count_params() - a.count_params(), 'extra weights')
for name in ('g_q_fast', 'g_cl', 'g_tr', 'p_q', 'p_cl_fast10', 'p_tr'):
    tf.keras.backend.clear_session()
    m = qseg2.build_p2_model(name, (256, 256, 1), 4, 2)
    print(name, 'ok,', m.count_params(), 'weights')
print('STAGE-7 CHECK PASSED')
