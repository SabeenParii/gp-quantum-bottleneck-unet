"""Stage-7 additions to qseg2 (specified in protocols/PROTOCOL_stage7_prespecified.txt).

TB - trigonometric block with a constant term: z = tanh(A cos((pi/2) x + phi) + b), b initialized to zero. The layer keeps the
name trig_replacement, and A and phi are created first with the same initializers as in qseg2_rev4.TrigLayer, so a model g_trb
built after set_seeds(s) starts from exactly the weights of g_tr with seed s (checked in check_stage7.py).
All other stage-7 runs use existing models unchanged. Call patch() once after importing qseg2.
"""
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers

import qseg2
import qseg2_stage6


class TrigBiasLayer(layers.Layer):
    def __init__(self, n=4, **kw):
        super().__init__(**kw)
        self.n = n

    def build(self, input_shape):
        self.A = self.add_weight(name="A", shape=(self.n, self.n), initializer="glorot_uniform")
        self.phi = self.add_weight(name="phi", shape=(self.n,), initializer=tf.keras.initializers.RandomUniform(0.0, 2 * np.pi))
        self.b = self.add_weight(name="b", shape=(self.n,), initializer="zeros")
        super().build(input_shape)

    def call(self, x):
        c = tf.cos(np.pi / 2 * tf.cast(x, tf.float32) + self.phi)
        return tf.tanh(tf.einsum("...i,ji->...j", c, self.A) + self.b)

    def compute_output_shape(self, input_shape):
        return input_shape

    def get_config(self):
        return {**super().get_config(), "n": self.n}


_prev_block = None


def _block(z, kind, n_qubits, n_layers, patch):
    if kind == "trb":
        return TrigBiasLayer(n_qubits, name="trig_replacement")(z)
    return _prev_block(z, kind, n_qubits, n_layers, patch)


def patch():
    global _prev_block
    qseg2_stage6.patch()
    if _prev_block is None:
        _prev_block = qseg2._block
        qseg2._block = _block
    qseg2.MODELS2.setdefault("g_trb", "Global bottleneck, trigonometric 4->4 layer with a constant term (24 parameters)")
    return qseg2
