"""Week-3 statistics: every ablation against the main model, paired by seed (seeds 0-4).

For each appliance, stage (PyTorch FP32 / deployed int8 TFLite) and precision, and for MAE and MCC:
mean ± std over seeds, mean paired difference (ablation − main) with a 95 % t confidence interval,
number of seeds where the ablation is better, and the two-sided Wilcoxon signed-rank p-value
(with 5 pairs the smallest possible p is 0.0625, so "consistent" = better in 5 of 5 seeds).

Usage (from the repo root): python scripts/make_stats.py
Output: results/ablation_stats.csv, results/ablation_summary.csv, figures/fig_ablations.png
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402
from scipy import stats           # noqa: E402

MAIN = 'seq2point_ta'
ABL = {'a1_no_attention': 'A1 no attention', 'a2_linear_input': 'A2 linear input',
       'a3_reactive_input': 'A3 + reactive power', 'a4_act_qat': 'A4 activation QAT',
       'r1_gap_free': 'R1 gap-free windows'}
APPS = ['laptop', 'livingroom_lamp', 'fridge']
SEEDS = [0, 1, 2, 3, 4]


def load(r='results'):
    dep = pd.concat([pd.read_csv(f) for f in glob.glob(f'{r}/deploy*.csv')], ignore_index=True)
    dep = dep[dep.appliance.isin(APPS) & dep.seed.isin(SEEDS)]
    dep['stage'] = 'tflite_' + dep['tflite']
    torch_files = [f'{r}/main.csv'] + [f'{r}/{m}.csv' for m in ABL if os.path.exists(f'{r}/{m}.csv')]
    tr = pd.concat([pd.read_csv(f) for f in torch_files], ignore_index=True)
    tr = tr[tr.appliance.isin(APPS) & tr.seed.isin(SEEDS) & tr.metric.isin(['MAE_W', 'MCC', 'F1'])]
    tr = tr.pivot_table(index=['model', 'appliance', 'precision', 'seed'], columns='metric', values='value').reset_index()
    tr['stage'] = 'pytorch'
    cols = ['model', 'appliance', 'precision', 'stage', 'seed', 'MAE_W', 'MCC', 'F1']
    return pd.concat([tr[cols], dep[cols]], ignore_index=True)


def paired(a, b, lower_better):
    d = a - b
    n = len(d)
    ci = stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
    better = int((d < 0).sum() if lower_better else (d > 0).sum())
    try:
        p = stats.wilcoxon(a, b).pvalue if n >= 5 and np.any(d != 0) else np.nan
    except ValueError:
        p = np.nan
    return d.mean(), ci, better, p


def main():
    os.makedirs('figures', exist_ok=True)
    df = load()
    summ = df.groupby(['appliance', 'model', 'stage', 'precision'])[['MAE_W', 'MCC', 'F1']] \
        .agg(['mean', 'std', 'count']).round(4)
    summ.columns = ['_'.join(c) for c in summ.columns]
    summ.reset_index().to_csv('results/ablation_summary.csv', index=False)

    rows = []
    comparisons = [(m, MAIN, ABL[m]) for m in ABL]
    for app in APPS:
        for stage in sorted(df.stage.unique()):
            for prec in sorted(df.precision.unique()):
                base = df[(df.model == MAIN) & (df.appliance == app) & (df.stage == stage) & (df.precision == prec)]
                if base.empty:
                    continue
                base = base.set_index('seed').sort_index()
                for model, ref, label in comparisons:
                    ab = df[(df.model == model) & (df.appliance == app) & (df.stage == stage) & (df.precision == prec)]
                    ab = ab.set_index('seed').sort_index()
                    s = base.index.intersection(ab.index)
                    if len(s) < 2:
                        continue
                    for metric, lower in [('MAE_W', True), ('MCC', False)]:
                        a, b = ab.loc[s, metric].values, base.loc[s, metric].values
                        dm, ci, better, p = paired(a, b, lower)
                        rows.append(dict(appliance=app, stage=stage, precision=prec, comparison=label, metric=metric,
                                         n_seeds=len(s), main_mean=b.mean(), main_std=b.std(ddof=1),
                                         ablation_mean=a.mean(), ablation_std=a.std(ddof=1), diff_mean=dm,
                                         diff_ci95=ci, seeds_better=better, wilcoxon_p=p))
        # deployment variant inside the main model: separate output tensors vs one shared int8 output
        for prec in ['fp32', 'w8_qat', 'w4_qat', 'w2_qat']:
            sh = df[(df.model == MAIN) & (df.appliance == app) & (df.stage == 'tflite_int8') & (df.precision == prec)]
            sp = df[(df.model == MAIN) & (df.appliance == app) & (df.stage == 'tflite_int8_split') & (df.precision == prec)]
            sh, sp = sh.set_index('seed').sort_index(), sp.set_index('seed').sort_index()
            s = sh.index.intersection(sp.index)
            if len(s) < 2:
                continue
            for metric, lower in [('MAE_W', True), ('MCC', False)]:
                a, b = sp.loc[s, metric].values, sh.loc[s, metric].values
                dm, ci, better, p = paired(a, b, lower)
                rows.append(dict(appliance=app, stage='tflite_int8 -> int8_split', precision=prec,
                                 comparison='split output tensors', metric=metric, n_seeds=len(s), main_mean=b.mean(),
                                 main_std=b.std(ddof=1), ablation_mean=a.mean(), ablation_std=a.std(ddof=1),
                                 diff_mean=dm, diff_ci95=ci, seeds_better=better, wilcoxon_p=p))
    res = pd.DataFrame(rows)
    res.round(4).to_csv('results/ablation_stats.csv', index=False)

    # ---- figure: deployed W4 QAT (int8_split) and FP32 per ablation, mean ± std over seeds ----
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.5))
    order = [MAIN] + list(ABL)
    labels = ['main'] + [ABL[m].split(' ', 1)[0] for m in ABL]
    for j, app in enumerate(APPS):
        for i, (metric, title) in enumerate([('MAE_W', 'MAE (W)'), ('MCC', 'MCC')]):
            ax = axes[i, j]
            for k, (stage, prec, col, lab) in enumerate([('pytorch', 'fp32', '#9AA3B2', 'FP32 (PyTorch)'),
                                                         ('tflite_int8_split', 'w4_qat', '#1F8A80', 'W4 QAT, int8 TFLite')]):
                mu, sd = [], []
                for m in order:
                    v = df[(df.model == m) & (df.appliance == app) & (df.stage == stage) & (df.precision == prec)][metric]
                    mu.append(v.mean() if len(v) else np.nan)
                    sd.append(v.std(ddof=1) if len(v) > 1 else 0)
                x = np.arange(len(order)) + (k - 0.5) * 0.38
                ax.bar(x, mu, 0.38, yerr=sd, color=col, capsize=3, label=lab)
            ax.set_xticks(np.arange(len(order)))
            ax.set_xticklabels(labels)
            ax.set_title(f'{app}: {title}', fontsize=10)
            if i == 0 and j == 0:
                ax.legend(fontsize=8)
    plt.suptitle('Ablations, mean ± std over seeds 0-4 (test month 15 Jun - 15 Jul 2013)', fontsize=11)
    plt.tight_layout()
    plt.savefig('figures/fig_ablations.png', dpi=130)
    print('-> results/ablation_stats.csv, results/ablation_summary.csv, figures/fig_ablations.png')


if __name__ == '__main__':
    main()
