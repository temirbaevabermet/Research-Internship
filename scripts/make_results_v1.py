"""Results v1 (D4): one table with baselines, PyTorch PTQ/QAT results and deployed TFLite results.

Usage (from the repo root, after run_baselines.py, run_main.py and run_deploy.py):
    python scripts/make_results_v1.py --seed 0
Output: results/results_v1.csv, figures/table1.md, figures/table1.png, figures/fig_precision_tradeoff.png
"""
import argparse
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt   # noqa: E402
import pandas as pd               # noqa: E402

ORDER_APP = ['kettle', 'fridge', 'htpc', 'laptop', 'livingroom_lamp']
LOW_POWER = {'laptop', 'livingroom_lamp'}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--results', default='results')
    ap.add_argument('--figures', default='figures')
    args = ap.parse_args()
    r, f = args.results, args.figures
    os.makedirs(f, exist_ok=True)

    base = pd.read_csv(os.path.join(r, 'baseline.csv'))
    main_ = pd.read_csv(os.path.join(r, 'main.csv'))
    dep = pd.read_csv(os.path.join(r, 'deploy.csv'))
    metrics = ['MAE_W', 'F1', 'MCC', 'SAE']

    def wide(df, stage):
        df = df[(df.seed == args.seed) & df.metric.isin(metrics)]
        w = df.pivot_table(index=['appliance', 'model', 'precision'], columns='metric', values='value').reset_index()
        w['stage'] = stage
        return w
    torch_rows = pd.concat([wide(base, 'pytorch'), wide(main_, 'pytorch')], ignore_index=True)
    dep = dep[dep.seed == args.seed].copy()
    dep['stage'] = 'tflite_' + dep['tflite']
    keep = ['appliance', 'model', 'precision', 'stage', 'weight_bits', *metrics,
            'tflite_KB', 'packed_weights_KB', 'act_peak_KB', 'latency_ms_cpu']
    res = pd.concat([torch_rows, dep[keep]], ignore_index=True)
    res['low_power'] = res['appliance'].isin(LOW_POWER)
    res['appliance'] = pd.Categorical(res['appliance'], ORDER_APP, ordered=True)
    res = res.sort_values(['appliance', 'stage', 'model', 'precision']).reset_index(drop=True)
    res.to_csv(os.path.join(r, 'results_v1.csv'), index=False)

    # ---- Table 1: what goes on the meter (deployed int8 TFLite) next to the references ----
    t = []
    for app in ORDER_APP:
        sub = res[res.appliance == app]

        def get(model, prec, stage):
            s = sub[(sub.model == model) & (sub.precision == prec) & (sub.stage == stage)]
            return s.iloc[0] if len(s) else None
        for label, row in [('Always OFF', get('always_off', 'fp32', 'pytorch')),
                           ('Zhang 2018 FP32 (10.2 M)', get('seq2point_zhang2018', 'fp32', 'pytorch')),
                           ('Main FP32 (PyTorch)', get('seq2point_ta', 'fp32', 'pytorch')),
                           ('Main W8 PTQ (PyTorch)', get('seq2point_ta', 'w8_ptq', 'pytorch')),
                           ('Main W4 PTQ (PyTorch)', get('seq2point_ta', 'w4_ptq', 'pytorch')),
                           ('Main W2 PTQ (PyTorch)', get('seq2point_ta', 'w2_ptq', 'pytorch')),
                           ('Main FP32 -> int8 TFLite', get('seq2point_ta', 'fp32', 'tflite_int8')),
                           ('Main W8 QAT -> int8 TFLite', get('seq2point_ta', 'w8_qat', 'tflite_int8')),
                           ('Main W4 QAT -> int8 TFLite', get('seq2point_ta', 'w4_qat', 'tflite_int8')),
                           ('Main W2 QAT -> int8 TFLite', get('seq2point_ta', 'w2_qat', 'tflite_int8'))]:
            if row is None:
                continue
            t.append({'Appliance': app, 'Model': label, 'MAE (W)': row.MAE_W, 'F1': row.F1, 'MCC': row.MCC,
                      'Weights (KB)': row.get('packed_weights_KB', float('nan')),
                      'Activations (KB)': row.get('act_peak_KB', float('nan'))})
    t1 = pd.DataFrame(t)
    fmt = t1.copy()
    for c, d in [('MAE (W)', 2), ('F1', 3), ('MCC', 3), ('Weights (KB)', 1), ('Activations (KB)', 2)]:
        fmt[c] = fmt[c].map(lambda v, d=d: '' if pd.isna(v) else f'{v:.{d}f}')
    with open(os.path.join(f, 'table1.md'), 'w') as fh:
        fh.write(f'Table 1. Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed {args.seed}. '
                 'Weights = packed weight storage at the model\'s bit-width; activations = peak int8 activation memory.\n\n')
        fh.write('| ' + ' | '.join(fmt.columns) + ' |\n|' + '---|' * len(fmt.columns) + '\n')
        for _, row in fmt.iterrows():
            fh.write('| ' + ' | '.join(str(v) for v in row.values) + ' |\n')
    fig, ax = plt.subplots(figsize=(11, 0.28 * len(fmt) + 0.6))
    ax.axis('off')
    tb = ax.table(cellText=fmt.values, colLabels=fmt.columns, loc='center', cellLoc='left')
    tb.auto_set_font_size(False)
    tb.set_fontsize(7.5)
    tb.scale(1, 1.15)
    plt.tight_layout()
    plt.savefig(os.path.join(f, 'table1.png'), dpi=160)
    plt.close(fig)

    # ---- Figure: deployed QAT models vs weight bits ----
    d = res[(res.stage == 'tflite_int8') & res.precision.str.endswith('_qat')].copy()
    fp = res[(res.stage == 'tflite_float32')].set_index('appliance')['MAE_W']
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for app, g in d.groupby('appliance', observed=True):
        g = g.sort_values('weight_bits', ascending=False)
        ls = '-' if app in LOW_POWER else '--'
        if app in fp.index:
            ax[0].plot(g.weight_bits.astype(int).astype(str), g.MAE_W / fp[app], 'o' + ls, label=app)
        ax[1].plot(g.weight_bits.astype(int).astype(str), g.MCC, 'o' + ls, label=app)
    ax[0].axhline(1, color='k', lw=.8)
    ax[0].axhline(1.15, color='grey', lw=.8, ls=':')
    ax[0].set(title='MAE relative to FP32 (deployed, int8 activations)', xlabel='weight bits', ylabel='MAE / MAE FP32')
    ax[1].set(title='MCC of ON/OFF state (deployed)', xlabel='weight bits', ylabel='MCC')
    ax[1].legend(fontsize=8)
    mem = d.groupby('weight_bits')[['packed_weights_KB', 'act_peak_KB']].mean().sort_index(ascending=False)
    mem.index = mem.index.astype(int).astype(str)
    mem.plot.bar(ax=ax[2], rot=0)
    ax[2].set(title='Memory per model', xlabel='weight bits', ylabel='KB')
    plt.tight_layout()
    plt.savefig(os.path.join(f, 'fig_precision_tradeoff.png'), dpi=130)
    plt.close(fig)
    print(open(os.path.join(f, 'table1.md')).read())
    print(f'-> {r}/results_v1.csv, {f}/table1.md, {f}/table1.png, {f}/fig_precision_tradeoff.png')


if __name__ == '__main__':
    main()
