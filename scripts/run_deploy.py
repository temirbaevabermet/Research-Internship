"""Convert the trained models of run_main.py to TFLite, test them, and measure memory.

For each appliance: FP32 model -> float32 TFLite and int8 TFLite; W8/W4/W2 QAT models -> int8 TFLite
(weights keep their 8/4/2-bit levels, stored as int8 by TFLite; activations int8).

Usage (from the repo root, after run_main.py):
    python scripts/run_deploy.py --config configs/exp1.yaml --seed 0
Output: results/deploy.csv, results/tflite/<appliance>_<precision>_<kind>.tflite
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
from src.models import build_main_model, count_macs                   # noqa: E402
from src.train import eval_idx, to_watts, true_watts                   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    ap.add_argument('--mode', choices=['quick', 'full'])
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--appliances', nargs='+')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.mode)
    names = args.appliances or list(cfg['appliances'])
    res_dir = cfg['paths']['results_dir']
    out = args.out or os.path.join(res_dir, 'deploy.csv')
    tfl_dir = os.path.join(res_dir, 'tflite')
    os.makedirs(tfl_dir, exist_ok=True)
    mc = cfg['model']
    macs = count_macs(cfg['preprocessing']['window'], mc['channels'], mc['kernels'], mc['att_dim'], mc['hidden'])

    prep, (agg_mean, agg_std) = prepare(load_splits(cfg), cfg, 'cpu')
    rows = []
    for name in names:
        a, data = cfg['appliances'][name], prep[name]
        te = data['test']
        idx = eval_idx(te, cfg)
        x_te = te['XW'][idx].numpy()
        true = true_watts(te, idx, cfg)
        g = torch.Generator().manual_seed(args.seed)
        tr_valid = data['train']['valid']
        rep = data['train']['XW'][tr_valid[torch.randint(0, len(tr_valid), (400,), generator=g)]].numpy()
        for prec, bits in [('fp32', None)] + [(f'w{b}_qat', b) for b in cfg['training']['wbits']]:
            path = os.path.join(res_dir, 'models', f'{name}_{prec}_seed{args.seed}.pt')
            if not os.path.exists(path):
                print(f'  missing {path}, skipped')
                continue
            model = build_main_model(cfg)
            model.load_state_dict(torch.load(path, map_location='cpu'))
            model.set_wbits(bits)                        # quantised levels are not stored in the state dict
            tfm = to_tf_module(model)
            diff = torch_tf_maxdiff(model, tfm, x_te[:256])
            kinds = [('float32', False), ('int8', True)] if prec == 'fp32' else [('int8', True)]
            for kind, int8 in kinds:
                mb = convert_tflite(tfm, rep, int8=int8)
                open(os.path.join(tfl_dir, f'{name}_{prec}_{kind}.tflite'), 'wb').write(mb)
                pred = to_watts(tflite_predict(mb, x_te), a['cap'])
                m = nilm_metrics(pred, true, a['on_w'])
                wbits = 32 if kind == 'float32' else (bits or 8)
                # watts per input LSB at a 200 W base load: how fine the int8 input is
                w_lsb = np.nan
                if int8:
                    dz = input_scale(mb) * agg_std
                    w_lsb = (200 + cfg['preprocessing']['log_scale_w']) * np.expm1(dz) \
                        if cfg['preprocessing']['input_transform'] == 'log1p' else dz
                rows.append(dict(task=cfg['task'], model='seq2point_ta', appliance=name, precision=prec,
                                 tflite=kind, seed=args.seed, weight_bits=wbits, **m,
                                 tflite_KB=len(mb) / 1024, packed_weights_KB=packed_weight_bytes(model, wbits) / 1024,
                                 act_peak_KB=activation_peak_bytes(mb) / 1024, latency_ms_cpu=latency_ms(mb),
                                 MACs=macs, input_W_per_LSB_at_200W=w_lsb, torch_tf_maxdiff=diff))
                print(f'{name:16s} {prec:7s}->{kind:7s} MAE {m["MAE_W"]:7.2f} W F1 {m["F1"]:.3f} MCC {m["MCC"]:.3f} '
                      f'| tflite {len(mb) / 1024:5.1f} KB, act {rows[-1]["act_peak_KB"]:5.2f} KB, '
                      f'{rows[-1]["latency_ms_cpu"]:.3f} ms | torch-tf {diff:.1e}')
            pd.DataFrame(rows).to_csv(out, index=False)
    print(f'-> {out}')


if __name__ == '__main__':
    main()
