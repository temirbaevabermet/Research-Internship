"""Models: Zhang 2018 Seq2Point baseline and the main Seq2Point + temporal attention model
with per-channel weight fake-quantisation (straight-through estimator) for QAT."""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------- baseline
class Seq2PointZhang(nn.Module):
    """Zhang et al. (2018) seq2point CNN: 5 conv layers (30, 30, 40, 50, 50 filters; kernels 10, 8, 6, 5, 5),
    dense 1024, one output (power). FP32, no attention, no ON/OFF head. Window 199 instead of 599."""

    def __init__(self, window=199):
        super().__init__()
        self.conv = nn.Sequential(
            nn.ConstantPad1d((4, 5), 0), nn.Conv1d(1, 30, 10), nn.ReLU(),
            nn.ConstantPad1d((3, 4), 0), nn.Conv1d(30, 30, 8), nn.ReLU(),
            nn.ConstantPad1d((2, 3), 0), nn.Conv1d(30, 40, 6), nn.ReLU(),
            nn.ConstantPad1d((2, 2), 0), nn.Conv1d(40, 50, 5), nn.ReLU(),
            nn.ConstantPad1d((2, 2), 0), nn.Conv1d(50, 50, 5), nn.ReLU())
        self.fc = nn.Sequential(nn.Flatten(), nn.Linear(50 * window, 1024), nn.ReLU(), nn.Linear(1024, 1))

    def forward(self, x):
        return self.fc(self.conv(x)).squeeze(1)


# ----------------------------------------------------------------------------- quantisation
def quant_weight(w, bits):
    """Per-output-channel symmetric quantisation. Below 8 bits the clipping ratio is searched
    (0.3..1.0 of max |w|) to minimise the squared error. Returns (integer levels, scale)."""
    wf = w.reshape(w.shape[0], -1)
    qmax = 2 ** (bits - 1) - 1
    amax = wf.abs().amax(1, keepdim=True).clamp_min(1e-8)
    ratios = [1.0] if bits >= 8 else torch.linspace(0.3, 1.0, 15).tolist()
    best_s = best_e = None
    for r in ratios:
        s = amax * r / qmax
        e = ((torch.clamp(torch.round(wf / s), -qmax, qmax) * s - wf) ** 2).sum(1, keepdim=True)
        if best_s is None:
            best_s, best_e = s, e
        else:
            m = e < best_e
            best_s, best_e = torch.where(m, s, best_s), torch.where(m, e, best_e)
    return torch.clamp(torch.round(wf / best_s), -qmax, qmax), best_s


def fake_quant(w, bits):
    if bits is None:
        return w
    with torch.no_grad():
        q, s = quant_weight(w, bits)
        wq = (q * s).reshape(w.shape)
    return w + (wq - w).detach()          # straight-through estimator


class QConv1d(nn.Conv1d):
    wbits = None

    def forward(self, x):
        return F.conv1d(x, fake_quant(self.weight, self.wbits), self.bias, self.stride, self.padding)


class QLinear(nn.Linear):
    wbits = None

    def forward(self, x):
        return F.linear(x, fake_quant(self.weight, self.wbits), self.bias)


# ----------------------------------------------------------------------------- activation fake-quantisation
class ActQuant(nn.Module):
    """Per-tensor asymmetric int8 fake-quantisation of activations (as TFLite does after calibration).
    Range = exponential moving average of the batch min / max during training, frozen in eval.
    Off (identity) while `bits` is None."""

    def __init__(self, momentum=0.99):
        super().__init__()
        self.bits, self.momentum = None, momentum
        self.register_buffer('lo', torch.tensor(0.0))
        self.register_buffer('hi', torch.tensor(0.0))
        self.register_buffer('ready', torch.tensor(False))

    def forward(self, x):
        if self.bits is None:
            return x
        if self.training:
            with torch.no_grad():
                lo, hi = x.min().clamp(max=0), x.max().clamp(min=0)
                if not bool(self.ready):
                    self.lo.copy_(lo), self.hi.copy_(hi), self.ready.fill_(True)
                else:
                    self.lo.mul_(self.momentum).add_((1 - self.momentum) * lo)
                    self.hi.mul_(self.momentum).add_((1 - self.momentum) * hi)
        levels = 2 ** self.bits - 1
        scale = ((self.hi - self.lo) / levels).clamp_min(1e-8)
        zp = torch.round(-self.lo / scale)
        q = torch.clamp(torch.round(x / scale) + zp, 0, levels)
        return x + ((q - zp) * scale - x).detach()


# ----------------------------------------------------------------------------- main model
class Seq2PointTA(nn.Module):
    """x[C x 199] -> Conv(16,k9)-ReLU-MaxPool2 -> Conv(32,k7)-ReLU-MaxPool2 -> Conv(32,k5)-ReLU -> h[32x49]
    temporal attention a = softmax(w2^T tanh(W1 h)); context = sum_t a_t h_t (A1 without attention: mean_t h_t);
    mid = h at the midpoint; [context, mid] -> FC(64)-ReLU -> FC(2): power (normalised) and ON/OFF logit.
    C = 1 (active power) or 2 (active + reactive power, A3)."""

    def __init__(self, window=199, channels=(16, 32, 32), kernels=(9, 7, 5), att_dim=16, hidden=64,
                 in_ch=1, attention=True):
        super().__init__()
        ch, ks = channels, kernels
        self.window, self.in_ch, self.attention = window, in_ch, attention
        self.conv1 = QConv1d(in_ch, ch[0], ks[0], padding=ks[0] // 2)
        self.conv2 = QConv1d(ch[0], ch[1], ks[1], padding=ks[1] // 2)
        self.conv3 = QConv1d(ch[1], ch[2], ks[2], padding=ks[2] // 2)
        if attention:
            self.att1 = QConv1d(ch[2], att_dim, 1)
            self.att2 = QConv1d(att_dim, 1, 1)
        self.fc1 = QLinear(2 * ch[2], hidden)
        self.fc2 = QLinear(hidden, 2)
        self.aq = nn.ModuleDict({k: ActQuant() for k in ['x', 'h1', 'h2', 'h3', 'cat', 'z']})

    @staticmethod
    def t_out(window):
        return (window // 2) // 2

    def features(self, x):
        h = self.aq['h1'](F.max_pool1d(F.relu(self.conv1(self.aq['x'](x))), 2))
        h = self.aq['h2'](F.max_pool1d(F.relu(self.conv2(h)), 2))
        return self.aq['h3'](F.relu(self.conv3(h)))

    def forward(self, x, return_attention=False):
        h = self.features(x)
        if self.attention:
            a = torch.softmax(self.att2(torch.tanh(self.att1(h))).squeeze(1), dim=1)
            ctx = (h * a.unsqueeze(1)).sum(2)
        else:
            a, ctx = None, h.mean(2)
        mid = h[:, :, h.shape[2] // 2]
        z = self.aq['z'](F.relu(self.fc1(self.aq['cat'](torch.cat([ctx, mid], 1)))))
        out = self.fc2(z)
        return (out[:, 0], out[:, 1], a) if return_attention else (out[:, 0], out[:, 1])

    def set_wbits(self, bits):
        for m in self.modules():
            if isinstance(m, (QConv1d, QLinear)):
                m.wbits = bits
        return self

    def set_abits(self, bits):
        """Activation fake-quantisation for activation-aware QAT (A4); None switches it off."""
        for m in self.aq.values():
            m.bits = bits
        return self

    def qlayers(self):
        return [(n, m) for n, m in self.named_modules() if isinstance(m, (QConv1d, QLinear))]


def build_main_model(cfg):
    m = cfg['model']
    in_ch = 2 if cfg['preprocessing'].get('reactive_input') else 1
    return Seq2PointTA(cfg['preprocessing']['window'], tuple(m['channels']), tuple(m['kernels']),
                       m['att_dim'], m['hidden'], in_ch=in_ch, attention=m.get('attention', True))


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_macs(window=199, ch=(16, 32, 32), ks=(9, 7, 5), att=16, hidden=64, in_ch=1, attention=True):
    t1, t2, t3 = window, window // 2, window // 4
    macs = t1 * ch[0] * ks[0] * in_ch + t2 * ch[1] * ch[0] * ks[1] + t3 * ch[2] * ch[1] * ks[2] + \
        2 * ch[2] * hidden + hidden * 2
    if attention:
        macs += t3 * att * ch[2] + t3 * att + t3 * ch[2]
    return macs


def macs_for(cfg):
    m = cfg['model']
    return count_macs(cfg['preprocessing']['window'], m['channels'], m['kernels'], m['att_dim'], m['hidden'],
                      2 if cfg['preprocessing'].get('reactive_input') else 1, m.get('attention', True))
