"""Load the experiment config and make runs repeatable."""
import os
import random

import numpy as np
import yaml


def load_config(path, mode=None):
    """Read a YAML config. `mode` ('quick' or 'full') overrides dataset.mode.

    Values that differ between quick and full mode ({quick: .., full: ..}) are resolved,
    so the rest of the code sees plain numbers.
    """
    cfg = _read(path)
    mode = mode or os.environ.get('NILM_MODE') or cfg['dataset']['mode']
    if mode not in ('quick', 'full'):
        raise ValueError(f'mode must be quick or full, got {mode!r}')
    cfg['dataset']['mode'] = mode
    cfg['dataset']['split_dates'] = cfg['dataset']['splits'][mode]
    for key, val in cfg['training'].items():
        if isinstance(val, dict) and set(val) == {'quick', 'full'}:
            cfg['training'][key] = val[mode]
    if os.environ.get('NILM_EPOCHS'):           # quick override for smoke tests
        cfg['training']['epochs'] = int(os.environ['NILM_EPOCHS'])
        cfg['training']['epochs_qat'] = min(cfg['training']['epochs_qat'], int(os.environ['NILM_EPOCHS']))
    if os.environ.get('NILM_DATA_DIR'):
        cfg['paths']['data_dir'] = os.environ['NILM_DATA_DIR']
    return cfg


def _merge(base, over):
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


def _read(path):
    """A config may start from another one: `base: exp1.yaml` (path relative to this file), then only the changes."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if 'base' in cfg:
        base = _read(os.path.join(os.path.dirname(os.path.abspath(path)), cfg.pop('base')))
        cfg = _merge(base, cfg)
    return cfg


def set_seed(seed, deterministic=True):
    """Seed Python, NumPy and PyTorch. With deterministic=True, two runs with the same
    seed on the same GPU give the same numbers (slightly slower)."""
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'
