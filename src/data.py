"""UK-DALE loading (NILMTK-format HDF5, read with pandas/PyTables) and seq2point windows."""
import os
import subprocess

import numpy as np
import pandas as pd
import torch


# ----------------------------------------------------------------------------- download / read
def download(url, dst):
    """Download once. The file is written to <dst>.part and renamed at the end,
    so an interrupted download never looks like a complete file."""
    if os.path.exists(dst):
        print(f'found {dst} ({os.path.getsize(dst) / 1e9:.2f} GB)')
        return
    os.makedirs(os.path.dirname(dst) or '.', exist_ok=True)
    print(f'downloading {url} -> {dst} (about 3.3 GB, 10-15 min)')
    subprocess.run(['wget', '-q', '--show-progress', '-O', dst + '.part', url], check=True)
    os.replace(dst + '.part', dst)


def _active_power(df):
    if isinstance(df.columns, pd.MultiIndex):
        cols = [c for c in df.columns if c[0] == 'power' and c[1] == 'active'] or \
               [c for c in df.columns if c[0] == 'power']
        return df[cols[0]]
    return df.iloc[:, 0]


def read_meter(store, building, meter, start, end, period_s=6, ffill_limit=5):
    """One meter between start and end on a regular `period_s` grid (gaps up to ffill_limit filled)."""
    key = f'/building{building}/elec/meter{meter}'
    try:
        df = store.select(key, where=[f"index>='{start}'", f"index<'{end}'"])
    except Exception:
        df = store[key]
        df = df[(df.index >= start) & (df.index < end)]
    s = _active_power(df).astype('float32')
    s = s[~s.index.duplicated()].sort_index()
    return s.resample(f'{period_s}s').mean().ffill(limit=ffill_limit)


def load_splits(cfg):
    """Returns {'train'|'val'|'test': {'agg': Series, 'apps': {name: Series}}} in watts."""
    d = cfg['dataset']
    path = os.path.join(cfg['paths']['data_dir'], d['file'])
    download(d['url'], path)
    store = pd.HDFStore(path, 'r')
    splits = {}
    try:
        for sp, (start, end) in d['split_dates'].items():
            mains = [read_meter(store, d['building'], m, start, end, d['sample_period_s'], d['ffill_limit'])
                     for m in d['mains']]
            agg = pd.concat(mains, axis=1).sum(axis=1, min_count=len(mains))
            apps = {name: read_meter(store, d['building'], a['meter'], start, end,
                                     d['sample_period_s'], d['ffill_limit'])
                    for name, a in cfg['appliances'].items()}
            splits[sp] = dict(agg=agg, apps=apps)
            print(f'{sp:5s} {start} -> {end}: aggregate samples {agg.notna().sum():,}')
    finally:
        store.close()
    return splits


# ----------------------------------------------------------------------------- windows
def input_transform(p, cfg):
    p = np.clip(np.asarray(p, dtype=np.float64), 0, None)
    pp = cfg['preprocessing']
    return np.log1p(p / pp['log_scale_w']) if pp['input_transform'] == 'log1p' else p


def train_stats(splits, cfg):
    """Mean / std of the transformed aggregate, from the TRAIN split only (no leakage)."""
    x = input_transform(splits['train']['agg'].dropna().values, cfg)
    return float(x.mean()), float(x.std())


def build_split(agg, app, a, mean, std, cfg, dev):
    """Windows for one appliance and one split.

    XW[i] = 199 input samples starting at i; target = appliance power at the midpoint i + H.
    `valid` holds the window starts that may be used (all, or only gap-free windows).
    """
    pp, period = cfg['preprocessing'], cfg['dataset']['sample_period_s']
    window = pp['window']
    df = pd.concat([agg.rename('agg'), app.rename('app')], axis=1, join='inner').dropna()
    x = ((input_transform(df['agg'].values, cfg) - mean) / std).astype(np.float32)
    yw = df['app'].clip(0, a['cap']).values.astype(np.float32)
    n = max(len(x) - window + 1, 0)
    if pp.get('skip_windows_across_gaps') and n > 0:
        t = np.round((df.index - df.index[0]).total_seconds().values).astype(np.int64)
        span = t[window - 1:] - t[:n]
        valid = np.flatnonzero(span == (window - 1) * period)
    else:
        valid = np.arange(n)
    X = torch.from_numpy(x).to(dev)
    return dict(index=df.index,
                XW=X.unfold(0, window, 1),
                Y=torch.from_numpy(yw / a['cap']).to(dev),
                ON=torch.from_numpy((yw >= a['on_w']).astype(np.float32)).to(dev),
                Y_W=yw, n_windows=n,
                valid=torch.from_numpy(valid).to(dev))


def prepare(splits, cfg, dev):
    """{appliance: {split: windows}} for every appliance in the config."""
    mean, std = train_stats(splits, cfg)
    prep = {}
    for name, a in cfg['appliances'].items():
        prep[name] = {sp: build_split(splits[sp]['agg'], splits[sp]['apps'][name], a, mean, std, cfg, dev)
                      for sp in splits}
        print(f'{name:16s}', {sp: len(prep[name][sp]['valid']) for sp in splits})
    return prep, (mean, std)
