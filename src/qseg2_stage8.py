"""Stage-8 additions to qseg2 (specified in protocols/PROTOCOL_stage8_prespecified.txt).

Q0   circuit without the ring of CNOT gates (product state), same encoding and rotations as the circuit:
     g_q0_fast (global, slot learning rate x100, as g_q_fast) and p_q0 (patch, shared rate, as p_q). The angles start from
     exactly those of g_q / p_q of the same seed.
MLP  positive control, a wider classical block 4 -> 64 -> 4 with tanh (layers mlp_hidden and classical_replacement): g_mlp.
FRZ  handicapped control, the dense block frozen at its initial weights: g_clfrz.
RES  residual slot at global placement: the decoder receives the bottleneck map plus the tiled slot output,
     g_q_fast_res (x100), g_cl_res and g_tr_res (shared rate).
Every model shares all common layers with g_q / p_q of the same seed (qseg2_stage4 code path). Call patch() once after
importing qseg2.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

import qseg2
import qseg2_stage3 as S3
import qseg2_stage4 as S4
import qseg2_stage7

NEW8 = ('g_q0_fast', 'p_q0', 'g_mlp', 'g_clfrz', 'g_q_fast_res', 'g_cl_res', 'g_tr_res')


def circuit_expvals_noent(x, w, ops, n=4):
    """As qseg.quantum_sim.circuit_expvals without the CNOT ring: every qubit evolves on its own."""
    from qseg.quantum_sim import _LETTERS
    theta = x * (np.pi / 2.0)
    qubits = [ops.stack([ops.cos(theta[:, i] / 2), ops.sin(theta[:, i] / 2)], axis=1) for i in range(n)]
    idx = _LETTERS[:n]
    psi = ops.einsum(",".join("b" + c for c in idx) + "->b" + idx, *qubits)
    psi = ops.to_complex(psi)
    L = ops.shape(w)[0]
    for l in range(L):
        for i in range(n):
            phi, th, om = w[l, i, 0], w[l, i, 1], w[l, i, 2]
            c, s = ops.cos(th / 2), ops.sin(th / 2)
            a, b = (phi + om) / 2, (phi - om) / 2
            u = ops.stack([
                ops.stack([ops.complex(ops.cos(a) * c, -ops.sin(a) * c), ops.complex(-ops.cos(b) * s, -ops.sin(b) * s)]),
                ops.stack([ops.complex(ops.cos(b) * s, -ops.sin(b) * s), ops.complex(ops.cos(a) * c, ops.sin(a) * c)]),
            ])
            out = "b" + idx[:i] + "z" + idx[i + 1:]
            psi = ops.einsum("z" + idx[i] + ",b" + idx + "->" + out, u, psi)
            psi = ops.reshape(psi, [-1] + [2] * n)
    prob = ops.abs2(psi)
    z = ops.const([1.0, -1.0])
    return ops.stack([ops.einsum("b" + idx + "," + idx[i] + "->b", prob, z) for i in range(n)], axis=1)


class NoEntCircuit(S4.ScaledCircuit):
    def call(self, inputs):
        from qseg.quantum_sim import tf_ops
        return circuit_expvals_noent(self.enc * tf.cast(inputs, tf.float32), self.k * tf.cast(self.qweights, tf.float32),
                                     tf_ops(), self.n_qubits)


class NoEntPatchCircuit(NoEntCircuit):
    def call(self, inputs):
        x = tf.cast(inputs, tf.float32); shape = tf.shape(x)
        return tf.reshape(super().call(tf.reshape(x, [-1, self.n_qubits])), shape)

    def compute_output_shape(self, input_shape):
        return input_shape


_prev_block = None


def _block(z, kind, n_qubits, n_layers, patch):
    if kind.endswith('_res'):
        kind = kind[:-4]
    if kind in ('q0', 'q0_fast'):
        k = S3.SLOT_SCALE if kind == 'q0_fast' else 1.0
        return (NoEntPatchCircuit if patch else NoEntCircuit)(n_qubits, n_layers, k=k, name='quantum_circuit')(z)
    if kind == 'mlp':
        h = layers.Dense(64, activation='tanh', name='mlp_hidden')(z)
        return layers.Dense(n_qubits, activation='tanh', name='classical_replacement')(h)
    if kind == 'clfrz':
        return layers.Dense(n_qubits, activation='tanh', name='classical_replacement', trainable=False)(z)
    return _prev_block(z, kind, n_qubits, n_layers, patch)


def build_res(name, input_shape=(256, 256, 1), n_qubits=4, n_q_layers=2,
              filters=(32, 64, 128, 256, 512), dropouts=(0.1, 0.1, 0.2, 0.2, 0.3)):
    """qseg2.build_p2_model, global placement, with the residual slot: decoder input = bottleneck map + tiled slot output."""
    assert name.startswith('g_') and name.endswith('_res'), name
    inputs = layers.Input(input_shape, name="input_image")
    skips, x = [], inputs
    for i, (f, d) in enumerate(zip(filters[:-1], dropouts[:-1])):
        x = qseg2.conv_block(x, f, d, name=f"enc{i + 1}")
        skips.append(x)
        x = layers.MaxPooling2D(2, name=f"pool{i + 1}")(x)
    x = qseg2.conv_block(x, filters[-1], dropouts[-1], name="bottleneck")
    side = input_shape[0] // 16
    xb = x
    z = layers.GlobalAveragePooling2D(name="gap")(x)
    z = layers.Dense(n_qubits, activation="tanh", name="pre_dense")(z)
    z = qseg2._block(z, name[2:], n_qubits, n_q_layers, patch=False)
    z = qseg2.Sever(name="sever")(z)
    z = layers.Dense(filters[-1], activation="relu", name="post_dense")(z)
    z = layers.Reshape((1, 1, filters[-1]), name="to_map")(z)
    x = layers.UpSampling2D(side, interpolation="nearest", name="tile")(z)
    x = layers.Add(name="slot_residual")([xb, x])
    for i, (f, s, d) in enumerate(zip(reversed(filters[:-1]), reversed(skips), reversed(dropouts[:-1]))):
        x = layers.UpSampling2D(2, name=f"up{i + 1}")(x)
        x = qseg2.conv_block(layers.Concatenate(name=f"concat{i + 1}")([x, s]), f, d, name=f"dec{i + 1}")
    return models.Model(inputs, qseg2.output_layer(x), name=f"P2_{name}")


_orig_base = None
_orig_scale_of = None


def _base_build(name, *args, **kwargs):
    if name.endswith('_res'):
        return build_res(name, *args, **kwargs)
    return _orig_base(name, *args, **kwargs)


def _scale_of(name):
    return _orig_scale_of(name[:-4] if name.endswith('_res') else name)


def patch():
    global _prev_block, _orig_base, _orig_scale_of
    if _prev_block is not None:                  # already patched (stage-4 patch() would not accept the stage-8 names)
        return qseg2
    qseg2_stage7.patch()
    if _prev_block is None:
        _prev_block = qseg2._block; qseg2._block = _block
    if _orig_base is None:
        _orig_base = S3._base_build; S3._base_build = _base_build
    if _orig_scale_of is None:
        _orig_scale_of = S4.scale_of; S4.scale_of = _scale_of
    if not set(NEW8) <= set(S4.NEW):
        S4.NEW = tuple(S4.NEW) + tuple(n for n in NEW8 if n not in S4.NEW)
    desc = {'g_q0_fast': 'Global bottleneck, circuit without CNOT gates, slot learning rate x100',
            'p_q0': 'Patch-wise bottleneck, circuit without CNOT gates',
            'g_mlp': 'Global bottleneck, classical 4->64->4 block (positive control)',
            'g_clfrz': 'Global bottleneck, Dense(4) frozen at its initial weights (handicapped control)',
            'g_q_fast_res': 'Global residual slot, circuit, slot learning rate x100',
            'g_cl_res': 'Global residual slot, Dense(4)', 'g_tr_res': 'Global residual slot, trigonometric'}
    for n, v in desc.items():
        qseg2.MODELS2.setdefault(n, v)
    return qseg2
