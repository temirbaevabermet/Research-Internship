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


def to_tf_module(model):
    """Same layers as Seq2PointTA, with the (fake-)quantised weights frozen as constants."""
    tf = _tf()
    from .models import fake_quant
    model = copy.deepcopy(model).cpu().eval()
    window, t3 = model.window, model.t_out(model.window)

    def qw(m):
        return fake_quant(m.weight.detach(), m.wbits).numpy()

    w = {}
    for n in ['conv1', 'conv2', 'conv3', 'att1', 'att2']:
        m = getattr(model, n)
        w[n] = (np.transpose(qw(m), (2, 1, 0)).copy(), m.bias.detach().numpy())
    for n in ['fc1', 'fc2']:
        m = getattr(model, n)
        w[n] = (qw(m).T.copy(), m.bias.detach().numpy())

    class TFSeq2Point(tf.Module):
        def __init__(self):
            super().__init__()
            self.window = window
            self.w = {k: (tf.Variable(v[0], trainable=False), tf.Variable(v[1], trainable=False)) for k, v in w.items()}

        @tf.function
        def __call__(self, x):                                       # x: (N, window, 1)
            def c(h, k):
                return tf.nn.conv1d(h, self.w[k][0], 1, 'SAME') + self.w[k][1]
            h = tf.nn.max_pool1d(tf.nn.relu(c(x, 'conv1')), 2, 2, 'VALID')
            h = tf.nn.max_pool1d(tf.nn.relu(c(h, 'conv2')), 2, 2, 'VALID')
            h = tf.nn.relu(c(h, 'conv3'))                            # (N, T3, C)
            e = c(tf.tanh(c(h, 'att1')), 'att2')                     # (N, T3, 1)
            a = tf.reshape(tf.nn.softmax(tf.reshape(e, [-1, t3]), axis=-1), [-1, t3, 1])
            ctx = tf.reduce_sum(h * a, axis=1)
            mid = h[:, t3 // 2, :]
            z = tf.nn.relu(tf.matmul(tf.concat([ctx, mid], 1), self.w['fc1'][0]) + self.w['fc1'][1])
            return tf.matmul(z, self.w['fc2'][0]) + self.w['fc2'][1]
    return TFSeq2Point()


def torch_tf_maxdiff(model, tfm, x):
    """Largest absolute difference between the PyTorch and the TensorFlow (float) outputs on windows x (N, W)."""
    import torch
    tf = _tf()
    with torch.no_grad():
        p, logit = copy.deepcopy(model).cpu().eval()(torch.from_numpy(x).unsqueeze(1))
    y = tfm(tf.constant(x[..., None])).numpy()
    return float(np.abs(y - np.stack([p.numpy(), logit.numpy()], 1)).max())


def convert_tflite(tfm, rep_windows, int8=True):
    """Float32 TFLite, or full-integer TFLite (int8 weights, activations, input and output)."""
    tf = _tf()
    cf = tfm.__call__.get_concrete_function(tf.TensorSpec([1, tfm.window, 1], tf.float32))
    conv = tf.lite.TFLiteConverter.from_concrete_functions([cf], tfm)
    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]

        def rep():
            for x in rep_windows:
                yield [x.reshape(1, tfm.window, 1).astype(np.float32)]
        conv.representative_dataset = rep
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()


def tflite_predict(model_bytes, x, bs=1024):
    """Raw outputs (N, 2) of a TFLite model on windows x (N, W); int8 input/output are (de)quantised."""
    tf = _tf()
    window = x.shape[1]
    it = tf.lite.Interpreter(model_content=model_bytes)
    inp = it.get_input_details()[0]
    try:
        it.resize_tensor_input(inp['index'], [bs, window, 1])
        it.allocate_tensors()
    except Exception:
        bs = 1
        it = tf.lite.Interpreter(model_content=model_bytes)
        it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    res = []
    for s in range(0, len(x), bs):
        xb = x[s:s + bs]
        nb = len(xb)
        if nb < bs:
            xb = np.concatenate([xb, np.zeros((bs - nb, window), np.float32)])
        xb = xb.reshape(bs, window, 1)
        if inp['dtype'] == np.int8:
            sc, zp = inp['quantization']
            xb = np.clip(np.round(xb / sc) + zp, -128, 127).astype(np.int8)
        it.set_tensor(inp['index'], xb)
        it.invoke()
        y = it.get_tensor(out['index']).astype(np.float32)
        if out['dtype'] == np.int8:
            sc, zp = out['quantization']
            y = (y - zp) * sc
        res.append(y[:nb])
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
