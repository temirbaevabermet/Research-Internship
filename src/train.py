"""Training and evaluation loops for the baseline and the main model."""
import copy
import math
import time

import numpy as np
import torch
import torch.nn.functional as F

from .metrics import nilm_metrics


def _half(cfg):
    return cfg['preprocessing']['window'] // 2


def eval_idx(split, cfg):
    """Every `eval_stride`-th valid window."""
    return split['valid'][::cfg['training']['eval_stride']]


def true_watts(split, idx, cfg):
    return split['Y_W'][idx.cpu().numpy() + _half(cfg)]


@torch.no_grad()
def predict_raw(model, split, idx, bs=8192):
    """Raw network output for the windows in idx: shape (n,) for the baseline, (n, 2) for the main model."""
    model.eval()
    outs = []
    for s in range(0, len(idx), bs):
        out = model(split['XW'][idx[s:s + bs]].unsqueeze(1))
        out = torch.stack(out[:2], 1) if isinstance(out, tuple) else out
        outs.append(out.float().cpu())
    return torch.cat(outs).numpy()


def to_watts(raw, cap):
    """Baseline: clip and denormalise. Main model: also gate with the ON/OFF head (prob > 0.5)."""
    if raw.ndim == 1:
        return np.clip(raw, 0, None) * cap
    p = np.clip(raw[:, 0], 0, None) * cap
    on = 1 / (1 + np.exp(-np.clip(raw[:, 1], -30, 30))) > 0.5
    return p * on


def evaluate(model, split, a, cfg, idx=None):
    idx = eval_idx(split, cfg) if idx is None else idx
    pred = to_watts(predict_raw(model, split, idx), a['cap'])
    true = true_watts(split, idx, cfg)
    return nilm_metrics(pred, true, a['on_w']), pred, true


def train(model, data, a, cfg, epochs, lr, kind, tag=''):
    """kind='baseline': Adam + MSE (Zhang 2018). kind='main': AdamW + OneCycle, MSE + weighted BCE on ON/OFF.
    The epoch with the lowest validation MAE is kept."""
    t, H = cfg['training'], _half(cfg)
    tr, va = data['train'], data['val']
    tr_idx = tr['valid'][::t['train_stride']]
    va_idx = eval_idx(va, cfg)
    if kind == 'baseline':
        opt, sched = torch.optim.Adam(model.parameters(), lr=lr), None
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        steps = max(epochs * math.ceil(len(tr_idx) / t['batch']), 1)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.2)
        p_on = float(tr['ON'].mean())
        pos_w = torch.tensor(float(np.clip((1 - p_on) / max(p_on, 1e-4), 1, 30)), device=tr['Y'].device)
    best, best_state, hist = float('inf'), copy.deepcopy(model.state_dict()), []
    for ep in range(epochs):
        model.train()
        t0, tot, nb = time.time(), 0.0, 0
        perm = tr_idx[torch.randperm(len(tr_idx), device=tr_idx.device)]
        for s in range(0, len(perm), t['batch']):
            b = perm[s:s + t['batch']]
            xb, yb = tr['XW'][b].unsqueeze(1), tr['Y'][b + H]
            if kind == 'baseline':
                loss = F.mse_loss(model(xb), yb)
            else:
                p, logit = model(xb)
                loss = F.mse_loss(p, yb) + t['lambda_cls'] * F.binary_cross_entropy_with_logits(
                    logit, tr['ON'][b + H], pos_weight=pos_w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if sched is not None:
                sched.step()
            tot += loss.item()
            nb += 1
        m, _, _ = evaluate(model, va, a, cfg, va_idx)
        hist.append(dict(epoch=ep + 1, loss=tot / max(nb, 1), val_MAE=m['MAE_W'], val_F1=m['F1'], val_MCC=m['MCC']))
        if m['MAE_W'] < best:
            best, best_state = m['MAE_W'], copy.deepcopy(model.state_dict())
        print(f'  [{tag}] ep {ep + 1:2d}/{epochs} loss {tot / max(nb, 1):.5f} val MAE {m["MAE_W"]:7.2f} W '
              f'F1 {m["F1"]:.3f} MCC {m["MCC"]:.3f} ({time.time() - t0:.0f}s)')
    model.load_state_dict(best_state)
    return model, hist
