"""Stage-9 additions to qseg2 (specified in protocols/PROTOCOL_stage9_prespecified.txt).

PC2  positive control with blocks that train. At the shared learning rate the stage-8 controls barely changed, so stage 9
     repeats the positive control with the slot learning rate x100 (the factor of g_q_fast in A5):
     g_mlp_fast  classical 4 -> 64 -> 4 block with tanh, both layers x100 (layers mlp_hidden and classical_replacement);
     g_cl_fast   Dense(4) block x100 (the A1 model, here with seeds 5-9).
     The comparator g_clfrz (dense block frozen at its initial weights) comes from stage 8.
Both models start from the initial weights of g_q of the same seed in every common layer, and their blocks start from the
effective initial values of g_mlp / g_cl of the same seed. Call patch() once after importing qseg2.
"""
import tensorflow as tf
from tensorflow.keras import layers

import qseg2
import qseg2_stage3 as S3
import qseg2_stage4 as S4
import qseg2_stage8

NEW9 = ('g_mlp_fast', 'g_cl_fast')
_prev_block = None


def _block(z, kind, n_qubits, n_layers, patch):
    if kind == 'mlp_fast':
        k = S3.SLOT_SCALE
        h = S4.ScaledDense(64, activation='tanh', k=k, name='mlp_hidden')(z)
        return S4.ScaledDense(n_qubits, activation='tanh', k=k, name='classical_replacement')(h)
    return _prev_block(z, kind, n_qubits, n_layers, patch)


def patch():
    global _prev_block
    if _prev_block is not None:
        return qseg2
    qseg2_stage8.patch()
    _prev_block = qseg2._block; qseg2._block = _block
    if not set(NEW9) <= set(S4.NEW):
        S4.NEW = tuple(S4.NEW) + tuple(n for n in NEW9 if n not in S4.NEW)
    qseg2.MODELS2.setdefault('g_mlp_fast', 'Global bottleneck, classical 4->64->4 block, slot learning rate x100 (positive control)')
    qseg2.MODELS2.setdefault('g_cl_fast', 'Global bottleneck, Dense(4), slot learning rate x100')
    return qseg2
