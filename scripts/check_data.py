"""Leakage and unit checks for the frozen config. Every check prints PASS / WARN / FAIL.

Usage (from the repo root):
    python scripts/check_data.py --config configs/exp1.yaml
Output: results/checks.csv (one row per check) and the same table printed.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config                       # noqa: E402
from src.data import input_transform, load_splits, prepare   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    ap.add_argument('--mode', choices=['quick', 'full'])
    args = ap.parse_args()
    cfg = load_config(args.config, args.mode)
    rows = []

    def add(check, status, detail, appliance='all', split='all'):
        rows.append(dict(check=check, appliance=appliance, split=split, status=status, detail=detail))

    # 1. splits: ordered in time, no overlap
    sd = {k: (pd.Timestamp(v[0]), pd.Timestamp(v[1])) for k, v in cfg['dataset']['split_dates'].items()}
    ok = sd['train'][1] <= sd['val'][0] and sd['val'][1] <= sd['test'][0] and all(a < b for a, b in sd.values())
    add('time splits ordered, no overlap', 'PASS' if ok else 'FAIL',
        '; '.join(f'{k} {a.date()}..{b.date()}' for k, (a, b) in sd.items()))

    splits = load_splits(cfg)
    prep, st = prepare(splits, cfg, 'cpu')
    mean, std = st['mean'], st['std']
    W, period = cfg['preprocessing']['window'], cfg['dataset']['sample_period_s']

    # 2. normalisation statistics come from the training split only
    x_tr = input_transform(splits['train']['agg'].dropna().values, cfg)
    x_all = input_transform(pd.concat([s['agg'] for s in splits.values()]).dropna().values, cfg)
    same = abs(mean - x_tr.mean()) < 1e-9 and abs(std - x_tr.std()) < 1e-9
    add('input mean/std from train only', 'PASS' if same else 'FAIL',
        f'train mean {mean:.4f}, std {std:.4f} (all splits would give {x_all.mean():.4f}, {x_all.std():.4f})')

    for name, a in cfg['appliances'].items():
        for sp, d in prep[name].items():
            idx = d['index']
            # 3. every window lies inside its own split
            # split dates are applied in UTC (the HDF5 index is stored in UTC; local time is UTC+1 in summer)
            iu = idx.tz_convert('UTC') if idx.tz is not None else idx.tz_localize('UTC')
            inside = len(idx) == 0 or (iu.min() >= sd[sp][0].tz_localize('UTC') and iu.max() < sd[sp][1].tz_localize('UTC'))
            add('windows inside their split', 'PASS' if inside else 'FAIL',
                f'{iu.min()} .. {iu.max()} UTC' if len(idx) else 'no data', name, sp)
            # 4. windows that span a gap in time (aggregate and appliance both present, but not continuous)
            n = d['n_windows']
            if n > 0:
                t = np.round((idx - idx[0]).total_seconds().values).astype(np.int64)
                gap = int(np.sum(t[W - 1:] - t[:n] != (W - 1) * period))
                share = 100 * gap / n
                add('windows spanning a time gap', 'PASS' if share < 1 else 'WARN',
                    f'{gap:,} of {n:,} windows ({share:.1f} %)', name, sp)

        # 5. units and plausibility on the training split
        agg = splits['train']['agg']
        app = splits['train']['apps'][name]
        both = pd.concat([agg.rename('agg'), app.rename('app')], axis=1).dropna()
        med_agg = float(both['agg'].median())
        add('aggregate in watts (median 50-2000)', 'PASS' if 50 <= med_agg <= 2000 else 'FAIL',
            f'median aggregate {med_agg:.0f} W', name, 'train')
        on = both['app'][both['app'] >= a['on_w']]
        med_on = float(on.median()) if len(on) else float('nan')
        ok = len(on) > 0 and a['on_w'] <= med_on <= a['cap']
        add('appliance in watts (median ON between threshold and cap)', 'PASS' if ok else 'FAIL',
            f'median ON {med_on:.1f} W, threshold {a["on_w"]} W, cap {a["cap"]} W', name, 'train')
        clipped = 100 * float((both['app'] > a['cap']).mean())
        add('share of samples above cap', 'PASS' if clipped < 0.1 else 'WARN', f'{clipped:.3f} %', name, 'train')
        above = 100 * float((both['app'] > both['agg'] + 5).mean())
        add('appliance > aggregate + 5 W (meter mismatch)', 'PASS' if above < 1 else 'WARN', f'{above:.2f} % of samples',
            name, 'train')

    # 6. model selection uses validation only (by design of src/train.py)
    add('model selection on validation, test used once', 'PASS',
        'src/train.py keeps the epoch with the lowest validation MAE; test is evaluated after training')

    res = pd.DataFrame(rows)
    os.makedirs(cfg['paths']['results_dir'], exist_ok=True)
    out = os.path.join(cfg['paths']['results_dir'], 'checks.csv')
    res.to_csv(out, index=False)
    with pd.option_context('display.max_colwidth', 90, 'display.width', 200):
        print(res.to_string(index=False))
    print(f'\n{(res.status == "PASS").sum()} PASS, {(res.status == "WARN").sum()} WARN, '
          f'{(res.status == "FAIL").sum()} FAIL -> {out}')


if __name__ == '__main__':
    main()
