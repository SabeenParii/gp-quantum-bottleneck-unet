"""Stage-6 additions to qseg2 (review experiments, specified in results/p2_stage6/PROTOCOL_stage6_prespecified.txt).

Positive control. Models g_z and p_z have a zero block in the slot: the block output is replaced by zeros, so the decoder
receives no information from the bottleneck code (the slot keeps its pre- and post-layers). The block has no weights.
All other stage-6 runs use existing models (g_q, g_cl, g_tr, g_id; *_wide; *_fast10/30) unchanged.
Call patch() once after importing qseg2 (qseg2_stage4.patch() is called here).
"""
import tensorflow as tf
from tensorflow.keras import layers

import qseg2
import qseg2_stage4

ZERO = ('g_z', 'p_z')
_prev_block = None


def _block(z, kind, n_qubits, n_layers, patch):
    if kind == 'z':
        return layers.Lambda(lambda t: tf.zeros_like(t), name='zero_block')(z)
    return _prev_block(z, kind, n_qubits, n_layers, patch)


def patch():
    global _prev_block
    qseg2_stage4.patch()
    if _prev_block is None:
        _prev_block = qseg2._block
        qseg2._block = _block
    for n in ZERO:
        qseg2.MODELS2.setdefault(n, f"{'Global' if n[0] == 'g' else 'Patch-wise'} bottleneck, zero block (positive control)")
    return qseg2
