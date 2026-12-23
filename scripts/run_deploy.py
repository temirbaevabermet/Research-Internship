"""Convert the trained models of run_main.py to TFLite, test them on the test month, and measure memory.

For each appliance and seed: FP32 model -> float32 TFLite and int8 TFLite; QAT models -> int8 TFLite
(weights keep their 8/4/2-bit levels, stored as int8 by TFLite; activations int8).
Every int8 model is tested twice: `int8` (power and ON/OFF logit share one int8 output tensor, as in Results v1)
and `int8_split` (two output tensors, each with its own int8 scale).

Usage (from the repo root, after run_main.py with the same config):
    python scripts/run_deploy.py --config configs/exp1.yaml --seeds 0 1 2 3 4
Output: results/deploy.csv, or results/deploy_<model_name>.csv for an ablation config;
        results/tflite/<model_name>/<appliance>_<precision>_<kind>_seed<k>.tflite (batch-1 models, as on the meter)
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config                                    # noqa: E402
from src.data import load_splits, prepare                              # noqa: E402
from src.deploy import (activation_peak_bytes, convert_tflite, input_scale, latency_ms,  # noqa: E402
                        packed_weight_bytes, tflite_predict, to_tf_module, torch_tf_maxdiff)
from src.metrics import nilm_metrics                                   # noqa: E402
from src.models import build_main_model, macs_for                      # noqa: E402
from src.train import eval_idx, to_watts, true_watts                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    ap.add_argument('--mode', choices=['quick', 'full'])
    ap.add_argument('--seeds', type=int, nargs='+', default=[0])
    ap.add_argument('--appliances', nargs='+')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.mode)
    names = args.appliances or list(cfg['appliances'])
    res_dir = cfg['paths']['results_dir']
    mname = cfg.get('model_name', 'seq2point_ta')
    out = args.out or os.path.join(res_dir, 'deploy.csv' if mname == 'seq2point_ta' else f'deploy_{mname}.csv')
    model_dir = os.path.join(res_dir, 'models', mname)
    tfl_dir = os.path.join(res_dir, 'tflite', mname)
    os.makedirs(tfl_dir, exist_ok=True)
    macs = macs_for(cfg)
    log1p = cfg['preprocessing']['input_transform'] == 'log1p'

    prep, st = prepare(load_splits(cfg), cfg, 'cpu')
    rows = []
    for seed in args.seeds:
        for name in names:
            a, data = cfg['appliances'][name], prep[name]
            te = data['test']
            idx = eval_idx(te, cfg)
            x_te = te['XW'][idx].numpy()                              # (N, C, W)
            true = true_watts(te, idx, cfg)
            g = torch.Generator().manual_seed(seed)
            tr_valid = data['train']['valid']
            rep = data['train']['XW'][tr_valid[torch.randint(0, len(tr_valid), (400,), generator=g)]].numpy()
            for prec, bits in [('fp32', None)] + [(f'w{b}_qat', b) for b in cfg['training']['wbits']]:
                path = os.path.join(model_dir, f'{name}_{prec}_seed{seed}.pt')
                if not os.path.exists(path):
                    print(f'  missing {path}, skipped')
                    continue
                model = build_main_model(cfg)
                model.load_state_dict(torch.load(path, map_location='cpu'), strict=False)
                model.set_wbits(bits).set_abits(None)        # TFLite calibrates the activations itself
                kinds = [('float32', False, False)] if prec == 'fp32' else []
                kinds += [('int8', True, False), ('int8_split', True, True)]
                for kind, int8, split in kinds:
                    tfm = to_tf_module(model, split_heads=split)
                    diff = torch_tf_maxdiff(model, tfm, x_te[:256])
                    mb = convert_tflite(tfm, rep, int8=int8, batch=1)        # the model that goes on the meter
                    open(os.path.join(tfl_dir, f'{name}_{prec}_{kind}_seed{seed}.tflite'), 'wb').write(mb)
                    fast = convert_tflite(tfm, rep, int8=int8, batch=None)   # same numbers, any batch size
                    pred = to_watts(tflite_predict(fast, x_te), a['cap'])
                    m = nilm_metrics(pred, true, a['on_w'])
                    wbits = 32 if kind == 'float32' else (bits or 8)
                    w_lsb = np.nan
                    if int8:                       # watts per input LSB at a 200 W base load
                        dz = input_scale(mb) * st['std']
                        w_lsb = (200 + cfg['preprocessing']['log_scale_w']) * np.expm1(dz) if log1p else dz
                    rows.append(dict(task=cfg['task'], model=mname, appliance=name, precision=prec, tflite=kind,
                                     seed=seed, weight_bits=wbits, **m, tflite_KB=len(mb) / 1024,
                                     packed_weights_KB=packed_weight_bytes(model, wbits) / 1024,
                                     act_peak_KB=activation_peak_bytes(mb) / 1024, latency_ms_cpu=latency_ms(mb),
                                     MACs=macs, input_W_per_LSB_at_200W=w_lsb, torch_tf_maxdiff=diff))
                    print(f'seed {seed} {name:16s} {prec:7s}->{kind:10s} MAE {m["MAE_W"]:7.2f} W F1 {m["F1"]:.3f} '
                          f'MCC {m["MCC"]:.3f} | tflite {len(mb) / 1024:5.1f} KB, act {rows[-1]["act_peak_KB"]:5.2f} KB')
                save(rows, out)
    print(f'-> {out}')


def save(rows, out):
    """Write rows; rows already in the file with the same (model, appliance, precision, tflite, seed) are replaced,
    all others are kept (for example appliances that were not re-run)."""
    new = pd.DataFrame(rows)
    if os.path.exists(out):
        old = pd.read_csv(out)
        key = ['model', 'appliance', 'precision', 'tflite', 'seed']
        old = old.merge(new[key].drop_duplicates().assign(_new=1), on=key, how='left')
        new = pd.concat([old[old._new.isna()].drop(columns='_new'), new], ignore_index=True)
    new.to_csv(out, index=False)


if __name__ == '__main__':
    main()
