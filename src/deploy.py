"""Deployment: rebuild the PyTorch model in TensorFlow, convert to full-integer (int8) TFLite,
run the TFLite model on the test windows, and measure size, activation memory and CPU latency."""
import copy
import math
import os
import time

import numpy as np

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')


def _tf():
    import warnings
    warnings.filterwarnings('ignore', message='.*tf.lite.Interpreter is deprecated.*')
    import tensorflow as tf
    tf.get_logger().setLevel('ERROR')
    return tf


def to_tf_module(model, split_heads=False):
    """Same layers as Seq2PointTA, with the (fake-)quantised weights frozen as constants.
    split_heads=True computes power and ON/OFF logit as two separate output tensors, so that in int8 TFLite
    each output gets its own quantisation scale (one shared scale for both is coarse for the power output)."""
    tf = _tf()
    from .models import fake_quant
    model = copy.deepcopy(model).cpu().eval()
    window, t3, in_ch, attention = model.window, model.t_out(model.window), model.in_ch, model.attention

    def qw(m):
        return fake_quant(m.weight.detach(), m.wbits).numpy()

    w = {}
    for n in ['conv1', 'conv2', 'conv3'] + (['att1', 'att2'] if attention else []):
        m = getattr(model, n)
        w[n] = (np.transpose(qw(m), (2, 1, 0)).copy(), m.bias.detach().numpy())
    for n in ['fc1', 'fc2']:
        m = getattr(model, n)
        w[n] = (qw(m).T.copy(), m.bias.detach().numpy())
    if split_heads:
        w2, b2 = w.pop('fc2')
        w['fc2p'], w['fc2l'] = (w2[:, :1].copy(), b2[:1].copy()), (w2[:, 1:].copy(), b2[1:].copy())

    class TFSeq2Point(tf.Module):
        def __init__(self):
            super().__init__()
            self.window, self.in_ch, self.split_heads = window, in_ch, split_heads
            self.w = {k: (tf.Variable(v[0], trainable=False), tf.Variable(v[1], trainable=False)) for k, v in w.items()}

        @tf.function
        def __call__(self, x):                                       # x: (N, window, C)
            def c(h, k):
                return tf.nn.conv1d(h, self.w[k][0], 1, 'SAME') + self.w[k][1]

            def d(h, k):
                return tf.matmul(h, self.w[k][0]) + self.w[k][1]
            h = tf.nn.max_pool1d(tf.nn.relu(c(x, 'conv1')), 2, 2, 'VALID')
            h = tf.nn.max_pool1d(tf.nn.relu(c(h, 'conv2')), 2, 2, 'VALID')
            h = tf.nn.relu(c(h, 'conv3'))                            # (N, T3, C)
            if attention:
                e = c(tf.tanh(c(h, 'att1')), 'att2')                 # (N, T3, 1)
                a = tf.reshape(tf.nn.softmax(tf.reshape(e, [-1, t3]), axis=-1), [-1, t3, 1])
                ctx = tf.reduce_sum(h * a, axis=1)
            else:
                ctx = tf.reduce_mean(h, axis=1)
            mid = h[:, t3 // 2, :]
            z = tf.nn.relu(d(tf.concat([ctx, mid], 1), 'fc1'))
            if split_heads:
                return {'power': d(z, 'fc2p'), 'logit': d(z, 'fc2l')}
            return d(z, 'fc2')
    return TFSeq2Point()


def _nwc(x):
    """(N, C, W) torch-style windows, or (N, W) single-channel windows -> (N, W, C) for TensorFlow."""
    x = np.asarray(x, np.float32)
    return x[..., None] if x.ndim == 2 else np.transpose(x, (0, 2, 1))


def _two_cols(y):
    if isinstance(y, dict):
        return np.concatenate([np.asarray(y['power']), np.asarray(y['logit'])], axis=1)
    return np.asarray(y)


def torch_tf_maxdiff(model, tfm, x):
    """Largest absolute difference between the PyTorch and the TensorFlow (float) outputs on windows x (N, C, W)."""
    import torch
    tf = _tf()
    xt = torch.from_numpy(np.asarray(x, np.float32))
    if xt.dim() == 2:
        xt = xt.unsqueeze(1)
    with torch.no_grad():
        p, logit = copy.deepcopy(model).cpu().eval()(xt)
    y = _two_cols({k: v.numpy() for k, v in tfm(tf.constant(_nwc(x))).items()} if tfm.split_heads
                  else tfm(tf.constant(_nwc(x))).numpy())
    return float(np.abs(y - np.stack([p.numpy(), logit.numpy()], 1)).max())


def convert_tflite(tfm, rep_windows, int8=True, batch=1):
    """Float32 TFLite, or full-integer TFLite (int8 weights, activations, input and output).
    batch=1 is the model that goes on the meter (sizes and memory are measured on it);
    batch=None gives a model with a free batch size, used only to evaluate the test month quickly."""
    tf = _tf()
    cf = tfm.__call__.get_concrete_function(tf.TensorSpec([batch, tfm.window, tfm.in_ch], tf.float32))
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], tfm)
    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep():
            for x in _nwc(rep_windows):
                yield [x[None]]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_predict(model_bytes, x, bs=1024):
    """Raw outputs (N, 2) = (power, logit) of a TFLite model on windows x (N, C, W).
    Uses the model's signature, so outputs are found by name: one tensor (N, 2), or two named 'power' and 'logit'.
    int8 inputs and outputs are (de)quantised here."""
    tf = _tf()
    x = _nwc(x)
    # without the XNNPACK delegate, which cannot change the batch size between calls
    it = tf.lite.Interpreter(model_content=model_bytes,
                             experimental_op_resolver_type=tf.lite.experimental.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES)
    runner = it.get_signature_runner()
    (in_name, ind), = runner.get_input_details().items()
    outd = runner.get_output_details()
    names = ['power', 'logit'] if set(outd) == {'power', 'logit'} else sorted(outd)
    res = []
    for s in range(0, len(x), bs):
        xb = x[s:s + bs]
        if ind['dtype'] == np.int8:
            sc, zp = ind['quantization']
            xb = np.clip(np.round(xb / sc) + zp, -128, 127).astype(np.int8)
        out = runner(**{in_name: xb})
        cols = []
        for n in names:
            y = out[n].astype(np.float32)
            if outd[n]['dtype'] == np.int8:
                sc, zp = outd[n]['quantization']
                y = (y - zp) * sc
            cols.append(y.reshape(len(xb), -1))
        res.append(np.concatenate(cols, axis=1))
    return np.concatenate(res)


def input_scale(model_bytes):
    tf = _tf()
    return float(tf.lite.Interpreter(model_content=model_bytes).get_input_details()[0]['quantization'][0])


def latency_ms(model_bytes, n=200):
    """Mean time of one inference (batch 1, one CPU thread) on the machine that runs this code (not the MCU)."""
    tf = _tf()
    it = tf.lite.Interpreter(model_content=model_bytes, num_threads=1)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    it.set_tensor(inp['index'], np.zeros(inp['shape'], inp['dtype']))
    it.invoke()
    t0 = time.perf_counter()
    for _ in range(n):
        it.invoke()
    return (time.perf_counter() - t0) / n * 1e3


def activation_peak_bytes(model_bytes):
    """Peak memory of tensors that are alive at the same time (activation SRAM estimate, batch 1)."""
    tf = _tf()
    it = tf.lite.Interpreter(model_content=model_bytes)
    it.allocate_tensors()
    ops = it._get_ops_details()
    td = {t['index']: t for t in it.get_tensor_details()}

    def size(i):
        return int(np.prod(td[i]['shape'])) * np.dtype(td[i]['dtype']).itemsize
    inputs = [d['index'] for d in it.get_input_details()]
    outputs = [d['index'] for d in it.get_output_details()]
    produced = {o: k for k, op in enumerate(ops) for o in op['outputs'] if o >= 0}
    act = set(produced) | set(inputs)
    first = {t: produced.get(t, 0) for t in act}
    last = dict(first)
    for k, op in enumerate(ops):
        for t in op['inputs']:
            if t in act:
                last[t] = max(last[t], k)
    for t in outputs:
        last[t] = len(ops)
    return max(sum(size(t) for t in act if first[t] <= k <= last[t]) for k in range(len(ops)))


def packed_weight_bytes(model, bits):
    """Flash for weights stored packed at `bits` per weight + fp32 per-channel scale + fp32 bias."""
    tot = 0
    for _, m in model.qlayers():
        o = m.weight.shape[0]
        tot += math.ceil(m.weight.numel() * bits / 8) + 4 * o + 4 * o
    return tot
