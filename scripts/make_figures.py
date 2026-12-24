"""Final figures and the multi-seed table (D7). Every figure is made from the CSV files in results/, never edited by hand.

Usage (from the repo root): python scripts/make_figures.py
Needs: results/baseline.csv, results/main.csv, results/deploy*.csv, results/a*_*.csv (week 3), results/ablation_stats.csv
Output: figures/fig2_size_vs_error.png, figures/fig3_ptq_vs_qat.png, figures/fig4_deployed_tradeoff.png,
        figures/fig5_ablations.png, figures/table2_multiseed.md, results/table2_multiseed.csv
"""
import glob
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

R, F = 'results', 'figures'
MAIN = 'seq2point_ta'
APPS = ['kettle', 'fridge', 'htpc', 'laptop', 'livingroom_lamp']
LABEL = {'kettle': 'Kettle', 'fridge': 'Fridge', 'htpc': 'HTPC', 'laptop': 'Laptop', 'livingroom_lamp': 'Lamp'}
INK, TEAL, GREY, CORAL = '#16213A', '#1F8A80', '#9AA3B2', '#D9603B'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlesize': 11, 'axes.titleweight': 'bold'})


def long_to_wide(df):
    df = df[df.metric.isin(['MAE_W', 'F1', 'MCC', 'SAE'])]
    return df.pivot_table(index=['model', 'appliance', 'precision', 'seed'], columns='metric', values='value').reset_index()


def mean_std(df, keys, col):
    g = df.groupby(keys)[col]
    return g.mean(), g.std(ddof=1).fillna(0), g.count()


def note(fig, text):
    fig.text(0.01, 0.005, text, fontsize=7.5, color='#5A6478', ha='left', va='bottom')


def main():
    os.makedirs(F, exist_ok=True)
    base = long_to_wide(pd.read_csv(f'{R}/baseline.csv'))
    main_ = long_to_wide(pd.read_csv(f'{R}/main.csv'))
    dep = pd.concat([pd.read_csv(f) for f in glob.glob(f'{R}/deploy*.csv')], ignore_index=True)

    # ---------- Fig. 2: model size vs error (FP32) ----------
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(APPS))
    zh = base[(base.model == 'seq2point_zhang2018') & (base.seed == 0)].set_index('appliance').reindex(APPS)['MAE_W']
    off = base[(base.model == 'always_off') & (base.seed == 0)].set_index('appliance').reindex(APPS)['MAE_W']
    mu, sd, n = mean_std(main_[main_.precision == 'fp32'], 'appliance', 'MAE_W')
    mu, sd, n = mu.reindex(APPS), sd.reindex(APPS), n.reindex(APPS)
    ax.bar(x - 0.2, zh, 0.4, color=GREY, label='Seq2Point, Zhang 2018 (10.2 M params, seed 0)')
    ax.bar(x + 0.2, mu, 0.4, yerr=sd, capsize=3, color=TEAL, label='Ours: Seq2Point + attention (13.8 k params)')
    ax.scatter(x, off, marker='_', s=500, color=CORAL, zorder=3, label='Always OFF')
    for i, (m, k) in enumerate(zip(mu, n)):
        if m > 5:      # inside the bar, so it never collides with the always-OFF marker
            ax.text(x[i] + 0.2, m - 0.6, f'{m:.1f}\nn={k}', ha='center', va='top', fontsize=8, color='white')
        else:
            ax.text(x[i] + 0.2, m + sd.iloc[i] + 0.4, f'{m:.1f}\nn={k}', ha='center', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels([LABEL[a] for a in APPS])
    ax.set_ylabel('MAE (W)')
    ax.set_title('A model 740x smaller gives errors similar to Seq2Point (FP32)')
    ax.legend(fontsize=8, frameon=False)
    note(fig, 'Test month 15 Jun-15 Jul 2013, UK-DALE house 1. Ours: mean ± std over n seeds.')
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(f'{F}/fig2_size_vs_error.png', dpi=200)
    plt.close(fig)

    # ---------- Fig. 3: PTQ vs QAT by weight bits (PyTorch) ----------
    apps3 = ['laptop', 'fridge', 'livingroom_lamp']
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
    for ax, app in zip(axes, apps3):
        d = main_[main_.appliance == app]
        fp = d[d.precision == 'fp32']['MAE_W']
        for kind, col in [('ptq', CORAL), ('qat', TEAL)]:
            ms, ss = [], []
            for b in [8, 4, 2]:
                v = d[d.precision == f'w{b}_{kind}']['MAE_W']
                ms.append(v.mean())
                ss.append(v.std(ddof=1) if len(v) > 1 else 0)
            ax.errorbar(['8', '4', '2'], ms, yerr=ss, marker='o', capsize=3, color=col, label=kind.upper())
        ax.axhline(fp.mean(), color=INK, lw=1, ls='--', label='FP32')
        ax.set_title(LABEL[app])
        ax.set_xlabel('weight bits')
        ax.set_ylabel('MAE (W)')
    axes[0].legend(fontsize=8, frameon=False)
    fig.suptitle('Below 8 bits, quantisation-aware training is needed', fontweight='bold')
    note(fig, 'PyTorch, weight-only fake quantisation, mean ± std over seeds 0-4.')
    fig.tight_layout(rect=(0, 0.04, 1, 0.95))
    fig.savefig(f'{F}/fig3_ptq_vs_qat.png', dpi=200)
    plt.close(fig)

    # ---------- Fig. 4: deployed trade-off for the laptop ----------
    dl = dep[(dep.model == MAIN) & (dep.appliance == 'laptop')]
    fp32 = dl[dl.tflite == 'float32']
    rows = [('FP32', fp32)] + [(f'W{b}', dl[(dl.precision == f'w{b}_qat') & (dl.tflite == 'int8_split')]) for b in [8, 4, 2]]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8))
    labels = [r[0] for r in rows]
    mae = [r[1].MAE_W.mean() for r in rows]
    mae_sd = [r[1].MAE_W.std(ddof=1) for r in rows]
    kb = [r[1].packed_weights_KB.mean() for r in rows]
    a1.bar(labels, mae, yerr=mae_sd, capsize=3, color=[GREY, TEAL, TEAL, TEAL])
    a1.axhline(mae[0] * 1.15, color=CORAL, ls=':', lw=1.2, label='FP32 + 15 % (criterion)')
    tm = base[(base.model == 'train_mean') & (base.appliance == 'laptop')]['MAE_W'].mean()
    a1.axhline(tm, color=INK, ls='--', lw=1, label=f'"Always ON" baseline ({tm:.1f} W)')
    for i, (m, s) in enumerate(zip(mae, mae_sd)):
        a1.text(i, m / 2, f'{m:.2f} W', ha='center', fontsize=9, color='white', fontweight='bold')
    a1.set_ylim(0, tm * 1.3)
    a1.set_ylabel('MAE (W)')
    a1.set_title('Laptop on the meter (int8 TFLite)')
    a1.legend(fontsize=8, frameon=False, loc='upper left', ncol=2)
    a2.bar(labels, kb, color=[GREY, TEAL, TEAL, TEAL])
    act = dl[dl.tflite == 'int8_split'].act_peak_KB.mean()
    a2.axhline(act, color=CORAL, ls=':', lw=1.2, label=f'peak activations, int8 ({act:.1f} KB)')
    for i, k in enumerate(kb):
        a2.text(i, k + 0.8, f'{k:.1f} KB', ha='center', fontsize=8)
    a2.set_ylabel('weights (KB)')
    a2.set_title('Weight memory per model')
    a2.legend(fontsize=8, frameon=False)
    note(fig, 'QAT models with separate int8 outputs, mean ± std over seeds 0-4. Weights counted packed at their bit-width.')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(f'{F}/fig4_deployed_tradeoff.png', dpi=200)
    plt.close(fig)

    # ---------- Fig. 5: ablations (deployed W4 QAT) ----------
    st = pd.read_csv(f'{R}/ablation_stats.csv')
    st = st[(st.stage == 'tflite_int8_split') & (st.precision == 'w4_qat')]
    comps = ['A1 no attention', 'A2 linear input', 'A3 + reactive power', 'A4 activation QAT', 'R1 gap-free windows']
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, app in zip(axes, ['laptop', 'livingroom_lamp', 'fridge']):
        s = st[(st.appliance == app) & (st.metric == 'MCC')].set_index('comparison').reindex(comps)
        y = np.arange(len(comps))
        cols = [TEAL if (b == 5) else (CORAL if b == 0 else GREY) for b in s.seeds_better.fillna(-1)]
        ax.barh(y, s.diff_mean, xerr=s.diff_ci95, color=cols, capsize=3)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(comps)
        ax.invert_yaxis()
        ax.set_title(f'{LABEL[app]} (main MCC {s.main_mean.dropna().iloc[0]:.2f})' if s.main_mean.notna().any() else LABEL[app])
        ax.set_xlabel('change in MCC vs main model')
    fig.suptitle('Ablations on the meter (W4 QAT, int8): reactive power is the only large effect', fontweight='bold')
    note(fig, 'Mean paired difference over seeds 0-4 with 95 % CI. Teal: better in 5/5 seeds; coral: worse in 5/5; grey: mixed. '
              'A3 not run at W2.')
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(f'{F}/fig5_ablations.png', dpi=200)
    plt.close(fig)

    # ---------- Table 2: multi-seed results ----------
    t = []
    for app in APPS:
        for label, sel in [('Always OFF', base[(base.model == 'always_off') & (base.appliance == app)]),
                           ('Zhang 2018 FP32', base[(base.model == 'seq2point_zhang2018') & (base.appliance == app)]),
                           ('Ours FP32', main_[(main_.appliance == app) & (main_.precision == 'fp32')])]:
            if len(sel):
                t.append(dict(appliance=LABEL[app], model=label, n_seeds=sel.seed.nunique(),
                              MAE=sel.MAE_W.mean(), MAE_std=sel.MAE_W.std(ddof=1), F1=sel.F1.mean(), MCC=sel.MCC.mean()))
        for b in [8, 4, 2]:
            sel = dep[(dep.model == MAIN) & (dep.appliance == app) & (dep.precision == f'w{b}_qat') &
                      (dep.tflite == ('int8_split' if (dep.tflite == 'int8_split').any() else 'int8'))]
            if not len(sel[sel.tflite == 'int8_split']):
                sel = dep[(dep.model == MAIN) & (dep.appliance == app) & (dep.precision == f'w{b}_qat') & (dep.tflite == 'int8')]
            if len(sel):
                t.append(dict(appliance=LABEL[app], model=f'Ours W{b} QAT, int8 TFLite', n_seeds=sel.seed.nunique(),
                              MAE=sel.MAE_W.mean(), MAE_std=sel.MAE_W.std(ddof=1), F1=sel.F1.mean(), MCC=sel.MCC.mean(),
                              weights_KB=sel.packed_weights_KB.mean()))
    t = pd.DataFrame(t)
    t.round(4).to_csv(f'{R}/table2_multiseed.csv', index=False)
    with open(f'{F}/table2_multiseed.md', 'w') as fh:
        fh.write('Table 2. Test month 15 Jun to 15 Jul 2013, UK-DALE house 1. Mean (± std) over n seeds; '
                 'deployed models use separate int8 outputs where available. Weights packed at their bit-width.\n\n')
        fh.write('| Appliance | Model | n | MAE (W) | F1 | MCC | Weights (KB) |\n|---|---|---|---|---|---|---|\n')
        for _, r in t.iterrows():
            sd = '' if pd.isna(r.MAE_std) else f' ± {r.MAE_std:.2f}'
            kb = '' if pd.isna(r.get('weights_KB', np.nan)) else f'{r.weights_KB:.1f}'
            fh.write(f'| {r.appliance} | {r.model} | {r.n_seeds} | {r.MAE:.2f}{sd} | {r.F1:.3f} | {r.MCC:.3f} | {kb} |\n')
    print(open(f'{F}/table2_multiseed.md').read())
    print('-> figures/fig2_size_vs_error.png, fig3_ptq_vs_qat.png, fig4_deployed_tradeoff.png, fig5_ablations.png, '
          'table2_multiseed.md; results/table2_multiseed.csv')


if __name__ == '__main__':
    main()
