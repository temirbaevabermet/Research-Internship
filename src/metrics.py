"""NILM metrics. All inputs are numpy arrays in watts."""
import numpy as np
from sklearn.metrics import f1_score, matthews_corrcoef, precision_score, recall_score


def nilm_metrics(pred, true, on_w):
    """MAE (W), SAE, and ON/OFF metrics with the appliance ON threshold.

    MCC is reported because F1 is high for appliances that are almost always ON
    (laptop: 'always ON' gives F1 0.91 but MCC 0).
    """
    pred, true = np.asarray(pred, np.float64), np.asarray(true, np.float64)
    on_t, on_p = true >= on_w, pred >= on_w
    return dict(
        MAE_W=float(np.mean(np.abs(pred - true))),
        SAE=float(abs(pred.sum() - true.sum()) / max(true.sum(), 1e-9)),
        F1=float(f1_score(on_t, on_p, zero_division=0)),
        Precision=float(precision_score(on_t, on_p, zero_division=0)),
        Recall=float(recall_score(on_t, on_p, zero_division=0)),
        MCC=float(matthews_corrcoef(on_t, on_p)) if on_t.any() and (~on_t).any() else 0.0,
    )


def to_rows(task, model, appliance, precision, metrics, seed):
    """Long format used by every results CSV: task, model, appliance, precision, metric, value, seed."""
    return [dict(task=task, model=model, appliance=appliance, precision=precision,
                 metric=k, value=v, seed=seed) for k, v in metrics.items()]


def save_rows(rows, path, seeds=None):
    """Write long-format rows to `path`. Rows already in the file with the same
    (model, appliance, precision, seed) as a new row are replaced; all other rows are kept."""
    import os
    import pandas as pd
    new = pd.DataFrame(rows)
    if os.path.exists(path) and len(new):
        old = pd.read_csv(path)
        key = ['model', 'appliance', 'precision', 'seed']
        done = new[key].drop_duplicates().assign(_new=1)
        old = old.merge(done, on=key, how='left')
        new = pd.concat([old[old._new.isna()].drop(columns='_new'), new], ignore_index=True)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    new.to_csv(path, index=False)
    return new
