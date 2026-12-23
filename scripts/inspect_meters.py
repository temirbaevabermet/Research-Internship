"""List the columns of every meter of a building, and the meter that has both active and apparent power (needed for A3).

Usage (from the repo root):
    python scripts/inspect_meters.py --config configs/exp1.yaml
Output: results/meter_columns.csv and the same list printed.
"""
import argparse
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.config import load_config                  # noqa: E402
from src.data import download, find_q_meter, meter_columns   # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', default='configs/exp1.yaml')
    args = ap.parse_args()
    cfg = load_config(args.config)
    d = cfg['dataset']
    path = os.path.join(cfg['paths']['data_dir'], d['file'])
    download(d['url'], path)
    with pd.HDFStore(path, 'r') as store:
        cols = meter_columns(store, d['building'])
        q = find_q_meter(store, d['building'])
    rows = [dict(meter=m, columns='; '.join(str(c) for c in cs)) for m, cs in cols.items()]
    res = pd.DataFrame(rows)
    os.makedirs(cfg['paths']['results_dir'], exist_ok=True)
    res.to_csv(os.path.join(cfg['paths']['results_dir'], 'meter_columns.csv'), index=False)
    with pd.option_context('display.max_colwidth', 120, 'display.width', 200, 'display.max_rows', 200):
        print(res.to_string(index=False))
    print(f'\nmains meter(s) in the config: {d["mains"]}')
    print(f'meter with active AND apparent power (for A3): {q if q is not None else "none -> A3 is not possible"}')


if __name__ == '__main__':
    main()
