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


def _power(df, kind='active', strict=False):
    """The ('power', kind) column; without strict, fall back to any power column (some meters store only apparent)."""
    if isinstance(df.columns, pd.MultiIndex):
        cols = [c for c in df.columns if c[0] == 'power' and c[1] == kind]
        if not cols and not strict:
            cols = [c for c in df.columns if c[0] == 'power']
        if not cols:
            raise KeyError(f'no ("power", "{kind}") column, columns are {list(df.columns)}')
        return df[cols[0]]
    if strict:
        raise KeyError(f'meter has plain columns {list(df.columns)}, cannot tell power kinds apart')
    return df.iloc[:, 0]


def _select(store, key, start, end):
    try:
        return store.select(key, where=[f"index>='{start}'", f"index<'{end}'"])
    except Exception:
        df = store[key]
        return df[(df.index >= start) & (df.index < end)]


def _grid(s, period_s, ffill_limit):
    s = s.astype('float32')
    s = s[~s.index.duplicated()].sort_index()
    return s.resample(f'{period_s}s').mean().ffill(limit=ffill_limit)


def read_meter(store, building, meter, start, end, period_s=6, ffill_limit=5):
    """One meter between start and end on a regular `period_s` grid (gaps up to ffill_limit filled)."""
    df = _select(store, f'/building{building}/elec/meter{meter}', start, end)
    return _grid(_power(df), period_s, ffill_limit)


def meter_columns(store, building):
    """{meter number: list of (physical quantity, type) columns} for every meter of a building."""
    out = {}
    for key in store.keys():
        if not key.startswith(f'/building{building}/elec/meter'):
            continue
        try:
            df = store.select(key, start=0, stop=3)
        except Exception:
            df = store[key].iloc[:3]
        out[int(key.rsplit('meter', 1)[1])] = [tuple(c) if isinstance(c, tuple) else c for c in df.columns]
    return dict(sorted(out.items()))


def find_q_meter(store, building):
    """First meter that records both active and apparent power (needed for reactive power Q)."""
    for m, cols in meter_columns(store, building).items():
        if ('power', 'active') in cols and ('power', 'apparent') in cols:
            return m
    return None


def read_reactive(store, building, meter, start, end, period_s=6, ffill_limit=5):
    """Reactive power Q = sqrt(max(S^2 - P^2, 0)) from a meter with active P and apparent S, on the same grid."""
    df = _select(store, f'/building{building}/elec/meter{meter}', start, end)
    p = _grid(_power(df, 'active', strict=True), period_s, ffill_limit)
    s = _grid(_power(df, 'apparent', strict=True), period_s, ffill_limit)
    return np.sqrt(np.clip(s ** 2 - p ** 2, 0, None)).astype('float32')


def load_splits(cfg):
    """Returns {'train'|'val'|'test': {'agg': Series, 'apps': {name: Series}}} in watts."""
    d = cfg['dataset']
    path = os.path.join(cfg['paths']['data_dir'], d['file'])
    download(d['url'], path)
    store = pd.HDFStore(path, 'r')
    splits = {}
    q_meter = None
    if cfg['preprocessing'].get('reactive_input'):
        q_meter = d.get('q_meter') or find_q_meter(store, d['building'])
        if q_meter is None:
            store.close()
            raise RuntimeError('reactive_input: no meter with both active and apparent power in this building')
        print(f'reactive power Q from meter {q_meter}')
    try:
        for sp, (start, end) in d['split_dates'].items():
            mains = [read_meter(store, d['building'], m, start, end, d['sample_period_s'], d['ffill_limit'])
                     for m in d['mains']]
            agg = pd.concat(mains, axis=1).sum(axis=1, min_count=len(mains))
            apps = {name: read_meter(store, d['building'], a['meter'], start, end,
                                     d['sample_period_s'], d['ffill_limit'])
                    for name, a in cfg['appliances'].items()}
            splits[sp] = dict(agg=agg, apps=apps)
            if q_meter is not None:
                splits[sp]['q'] = read_reactive(store, d['building'], q_meter, start, end,
                                                d['sample_period_s'], d['ffill_limit'])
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
    """Mean / std of the transformed aggregate (and of Q), from the TRAIN split only (no leakage)."""
    x = input_transform(splits['train']['agg'].dropna().values, cfg)
    st = dict(mean=float(x.mean()), std=float(x.std()))
    if 'q' in splits['train']:
        q = input_transform(splits['train']['q'].dropna().values, cfg)
        st.update(q_mean=float(q.mean()), q_std=float(q.std()))
    return st


def build_split(sp_data, app, a, st, cfg, dev):
    """Windows for one appliance and one split.

    XW[i] has shape (channels, 199): the input samples starting at i (channel 0 = aggregate active power,
    channel 1 = reactive power Q when enabled); target = appliance power at the midpoint i + H.
    `valid` holds the window starts that may be used (all, or only gap-free windows).
    """
    pp, period = cfg['preprocessing'], cfg['dataset']['sample_period_s']
    window = pp['window']
    parts = [sp_data['agg'].rename('agg'), app.rename('app')]
    if 'q' in sp_data:
        parts.append(sp_data['q'].rename('q'))
    df = pd.concat(parts, axis=1, join='inner').dropna()
    chans = [(input_transform(df['agg'].values, cfg) - st['mean']) / st['std']]
    if 'q' in df:
        chans.append((input_transform(df['q'].values, cfg) - st['q_mean']) / st['q_std'])
    x = np.stack(chans, axis=1).astype(np.float32)                       # (L, C)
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
                XW=X.unfold(0, window, 1),                                  # (n, C, window), a view
                Y=torch.from_numpy(yw / a['cap']).to(dev),
                ON=torch.from_numpy((yw >= a['on_w']).astype(np.float32)).to(dev),
                Y_W=yw, n_windows=n,
                valid=torch.from_numpy(valid).to(dev))


def prepare(splits, cfg, dev):
    """{appliance: {split: windows}} for every appliance in the config."""
    st = train_stats(splits, cfg)
    prep = {}
    for name, a in cfg['appliances'].items():
        prep[name] = {sp: build_split(splits[sp], splits[sp]['apps'][name], a, st, cfg, dev) for sp in splits}
        print(f'{name:16s}', {sp: len(prep[name][sp]['valid']) for sp in splits})
    return prep, st
