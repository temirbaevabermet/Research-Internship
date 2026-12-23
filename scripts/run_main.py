"""Main experiments: Seq2Point + temporal attention, FP32, then PTQ and QAT at the weight bit-widths
of the config (8 / 4 / 2). PyTorch fake-quantised evaluation; int8 TFLite deployment comes later (deploy.py).

Usage (from the repo root):
    python scripts/run_main.py --config configs/exp1.yaml --seeds 0 --fp32-only      # main experiment 1
    python scripts/run_main.py --config configs/exp1.yaml --seeds 0                  # + PTQ / QAT
Output: results/main.csv, or results/<model_name>.csv for an ablation config (long format; precision = fp32, w8_ptq, ...),
        results/history_<model_name>.csv (validation curve per epoch),
        results/models/<model_name>/<appliance>_<precision>_seed<k>.pt
"""
import argparse
import copy
import os
import sys
import time

import pandas as pd
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import device, load_config, set_seed                     # noqa: E402
from src.data import load_splits, prepare                                # noqa: E402
from src.metrics import save_rows, to_rows                               # noqa: E402
from src.models import build_main_model, count_params, macs_for         # noqa: E402
from src.train import evaluate, train                                    # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    ap.add_argument('--mode', choices=['quick', 'full'])
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--appliances', nargs='+')
    ap.add_argument('--fp32-only', action='store_true')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.mode)
    t = cfg['training']
    seeds = args.seeds or cfg['seeds'][:1]
    names = args.appliances or list(cfg['appliances'])
    res_dir = cfg['paths']['results_dir']
    mname = cfg.get('model_name', 'seq2point_ta')
    out = args.out or os.path.join(res_dir, 'main.csv' if mname == 'seq2point_ta' else f'{mname}.csv')
    model_dir = os.path.join(res_dir, 'models', mname)
    os.makedirs(model_dir, exist_ok=True)
    dev = device()
    m0 = build_main_model(cfg)
    print(f'{mname} | device {dev} | mode {cfg["dataset"]["mode"]} | seeds {seeds} | params {count_params(m0):,} | '
          f'MACs {macs_for(cfg):,} | wbits {t["wbits"]} | act_bits {t.get("act_bits")}')

    prep, _ = prepare(load_splits(cfg), cfg, dev)
    rows, hist_rows, t_start = [], [], time.time()

    def keep(model, name, prec, seed, hist=None):
        torch.save(model.state_dict(), os.path.join(model_dir, f'{name}_{prec}_seed{seed}.pt'))
        for h in hist or []:
            hist_rows.append(dict(appliance=name, precision=prec, seed=seed, **h))

    for seed in seeds:
        for name in names:
            a, data = cfg['appliances'][name], prep[name]
            print(f'\n===== seed {seed} | {name} (ON >= {a["on_w"]} W, cap {a["cap"]} W) =====')
            set_seed(seed, t['deterministic'])
            fp = build_main_model(cfg).to(dev)
            fp, hist = train(fp, data, a, cfg, t['epochs'], t['lr'], 'main', f'{name} fp32')
            m, _, _ = evaluate(fp, data['test'], a, cfg)
            rows += to_rows(cfg['task'], mname, name, 'fp32', m, seed)
            keep(fp, name, 'fp32', seed, hist)
            print(f'  TEST fp32: MAE {m["MAE_W"]:.2f} W | F1 {m["F1"]:.3f} | MCC {m["MCC"]:.3f}')
            if not args.fp32_only:
                for b in t['wbits']:
                    q = copy.deepcopy(fp).set_wbits(b)
                    m, _, _ = evaluate(q, data['test'], a, cfg)
                    rows += to_rows(cfg['task'], mname, name, f'w{b}_ptq', m, seed)
                    print(f'  TEST w{b} PTQ: MAE {m["MAE_W"]:.2f} W | F1 {m["F1"]:.3f} | MCC {m["MCC"]:.3f}')
                    set_seed(seed, t['deterministic'])
                    q.set_abits(t.get('act_bits'))          # A4: int8 activations during QAT
                    q, hist = train(q, data, a, cfg, t['epochs_qat'], t['lr_qat'], 'main', f'{name} w{b} QAT')
                    m, _, _ = evaluate(q, data['test'], a, cfg)
                    rows += to_rows(cfg['task'], mname, name, f'w{b}_qat', m, seed)
                    keep(q, name, f'w{b}_qat', seed, hist)
                    print(f'  TEST w{b} QAT: MAE {m["MAE_W"]:.2f} W | F1 {m["F1"]:.3f} | MCC {m["MCC"]:.3f}')
            save_rows(rows, out, seeds)
            pd.DataFrame(hist_rows).to_csv(os.path.join(res_dir, f'history_{mname}.csv'), index=False)

    res = save_rows(rows, out, seeds)
    print(f'\ntotal time {(time.time() - t_start) / 60:.1f} min -> {out}')
    table = res[res.metric.isin(['MAE_W', 'F1', 'MCC'])].pivot_table(
        index=['appliance', 'precision'], columns='metric', values='value', aggfunc='mean')
    print(table.round(3).to_string())


if __name__ == '__main__':
    main()
