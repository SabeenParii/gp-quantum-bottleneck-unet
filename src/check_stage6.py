"""Pre-flight check of the stage-6 models (no training): the zero-block models build, their block output is exactly zero,
and every other stage-6 model builds. Prints STAGE-6 CHECK PASSED at the end."""
import numpy as np
import tensorflow as tf
import qseg2
import qseg2_stage6

qseg2_stage6.patch()
x = np.random.default_rng(0).random((2, 256, 256, 1)).astype(np.float32)
for name in ('g_z', 'p_z'):
    tf.keras.backend.clear_session()
    m = qseg2.build_p2_model(name, (256, 256, 1), 4, 2)
    z = tf.keras.Model(m.inputs, m.get_layer('zero_block').output)(x)
    assert float(tf.reduce_max(tf.abs(z))) == 0.0, name
    assert m(x).shape == (2, 256, 256, 1), name
    print(name, 'ok, zero block output shape', tuple(z.shape))
for name in ('g_q', 'g_cl', 'g_tr', 'g_id', 'g_q_wide', 'p_q_wide', 'g_tr_wide', 'p_tr_wide',
             'g_cl_fast30', 'p_q_fast10', 'p_cl_fast10', 'p_tr_fast10'):
    tf.keras.backend.clear_session()
    m = qseg2.build_p2_model(name, (256, 256, 1), 4, 2)
    print(name, 'ok,', m.count_params(), 'weights')
print('STAGE-6 CHECK PASSED')
