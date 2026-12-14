"""Baselines (D3): always-OFF, train mean and Seq2Point (Zhang 2018, FP32) on the frozen config.

Usage (from the repo root):
    python scripts/run_baselines.py --config configs/exp1.yaml --seeds 0
    python scripts/run_baselines.py --config configs/exp1.yaml --seeds 0 1 2 3 4
Output: results/baseline.csv (long format). Rows of the seeds that are re-run are replaced.
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import device, load_config, set_seed          # noqa: E402
from src.data import load_splits, prepare                     # noqa: E402
from src.metrics import nilm_metrics, save_rows, to_rows      # noqa: E402
from src.models import Seq2PointZhang, count_params           # noqa: E402
from src.train import eval_idx, evaluate, train, true_watts   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    ap.add_argument('--mode', choices=['quick', 'full'])
    ap.add_argument('--seeds', type=int, nargs='+')
    ap.add_argument('--appliances', nargs='+')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = load_config(args.config, args.mode)
    seeds = args.seeds or cfg['seeds'][:1]
    names = args.appliances or list(cfg['appliances'])
    out = args.out or os.path.join(cfg['paths']['results_dir'], 'baseline.csv')
    dev = device()
    print(f'device {dev} | mode {cfg["dataset"]["mode"]} | seeds {seeds} | epochs {cfg["training"]["epochs"]}')

    prep, _ = prepare(load_splits(cfg), cfg, dev)
    print(f'Seq2Point (Zhang 2018) parameters: {count_params(Seq2PointZhang(cfg["preprocessing"]["window"])):,}')

    rows, t_start = [], time.time()
    for seed in seeds:
        for name in names:
            a, data = cfg['appliances'][name], prep[name]
            te = data['test']
            idx = eval_idx(te, cfg)
            true = true_watts(te, idx, cfg)
            rows += to_rows(cfg['task'], 'always_off', name, 'fp32', nilm_metrics(np.zeros_like(true), true, a['on_w']), seed)
            mean_w = float(data['train']['Y_W'].mean())
            rows += to_rows(cfg['task'], 'train_mean', name, 'fp32', nilm_metrics(np.full_like(true, mean_w), true, a['on_w']), seed)

            print(f'\n===== seed {seed} | {name} (ON >= {a["on_w"]} W) =====')
            set_seed(seed, cfg['training']['deterministic'])
            model = Seq2PointZhang(cfg['preprocessing']['window']).to(dev)
            model, _ = train(model, data, a, cfg, cfg['training']['epochs'], cfg['training']['lr_baseline'],
                             'baseline', f'{name} zhang')
            m, _, _ = evaluate(model, te, a, cfg, idx)
            rows += to_rows(cfg['task'], 'seq2point_zhang2018', name, 'fp32', m, seed)
            print(f'  TEST: MAE {m["MAE_W"]:.2f} W | F1 {m["F1"]:.3f} | MCC {m["MCC"]:.3f} | SAE {m["SAE"]:.3f}')
            save_rows(rows, out, seeds)          # save after every model, so a crash keeps finished work

    res = save_rows(rows, out, seeds)
    print(f'\ntotal time {(time.time() - t_start) / 60:.1f} min -> {out}')
    table = res[res.metric.isin(['MAE_W', 'F1', 'MCC'])].pivot_table(
        index='appliance', columns=['metric', 'model'], values='value', aggfunc='mean')
    print(table.round(3).to_string())


if __name__ == '__main__':
    main()
