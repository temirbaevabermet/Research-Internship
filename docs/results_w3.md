# Week 3 results: ablations with 5 seeds (F3, I28)

Plan: `docs/plan_w3.md`. Runs: `notebooks/04_ablations.ipynb` (Kaggle, two versions), seeds 0–4, quick mode,
test month 15 Jun to 15 Jul 2013, appliances laptop, living-room lamp and fridge.
Statistics: `scripts/make_stats.py` → `results/ablation_stats.csv` (paired comparisons), `results/ablation_summary.csv`
(mean ± std of every configuration), `figures/fig_ablations.png`.

**How to read the statistics.** Every ablation is compared with the main model on the same seed (paired). With 5 seeds,
the two-sided Wilcoxon signed-rank test cannot go below p = 0.0625, so no difference can be "significant" at 0.05.
A result is called **consistent** when the ablation is better (or worse) in **5 of 5 seeds**; "± x" after a difference
is the 95 % t confidence interval of the mean paired difference.

## 1. Main model over 5 seeds (H1 for the laptop)

| Laptop (median ON 20 W) | MAE (W) | F1 | MCC |
|---|---|---|---|
| FP32 | 8.06 ± 0.25 | 0.911 ± 0.009 | 0.289 ± 0.061 |
| W8 QAT → int8 TFLite (split outputs) | 8.50 ± 0.41 (+5.5 %) | 0.896 | 0.249 |
| W4 QAT → int8 TFLite (split outputs) | 8.43 ± 0.43 (+4.6 %) | 0.898 | 0.241 |
| W2 QAT → int8 TFLite (split outputs) | 8.32 ± 0.55 (+3.2 %) | 0.896 | 0.232 |
| Train-mean baseline ("always ON") | 11.29 | 0.911 | 0 |

**H1 holds for the laptop over 5 seeds:** deployed 2-bit models stay within + 15 % MAE (+ 3.2 %) and − 0.05 F1 (− 0.015),
and beat the trivial baselines on MAE and MCC. ON/OFF detection stays weak (MCC 0.23–0.29), as in week 2.
The lamp is still not detected by any configuration (MCC ≤ 0.10).

## 2. Ablations (paired by seed)

| Ablation | Laptop | Lamp | Fridge | Verdict |
|---|---|---|---|---|
| **A1** no attention (13.2 k parameters, −4 % MACs) | FP32 MAE −0.12 ± 0.34 W, MCC −0.05 ± 0.15; W4 deployed −0.23 ± 0.52 W | no change in MCC | FP32 MCC +0.014 (better in 5/5 seeds), MAE −0.31 W | Attention brings **no measurable benefit**; it can be removed. The pre-set criterion (MCC within 0.02) is met for fridge and lamp but not proven for the laptop, whose MCC varies too much between seeds (std 0.06) |
| **A2** linear input instead of log1p | W4 deployed MAE +0.37 ± 0.35 W (worse in 5/5 seeds) | FP32 MCC +0.07 (5/5), still ≤ 0.10 | FP32 MAE +0.57 W, MCC −0.018 (worse in 5/5); W2 deployed +1.67 W (worse in 5/5) | **log1p input is better** for the laptop after deployment and for the fridge; keep it |
| **A3** + reactive power Q | no change | MCC 0.06–0.08 (target 0.2 not reached) | **FP32 MAE 16.69 → 9.03 W, MCC 0.727 → 0.895; W4 deployed 19.59 → 9.99 W, MCC 0.674 → 0.885 (better in 5/5 seeds)** | Q does not help the lamp, but **halves the fridge error**; the deployed 4-bit model with Q is better than the FP32 model without it and than Zhang 2018 (14.47 W) |
| **A4** activation-aware QAT | no change (W4 +0.05 ± 0.21 W) | no change | no change (W4 −0.13 ± 2.0 W) | **No benefit**; the fridge deployment loss is not explained by missing activation quantisation in training |
| **R1** gap-free windows | FP32 MAE 8.06 → 7.52 W (5/5), W4 deployed 8.43 → 7.76 W (5/5); MCC unchanged | no change | no change | Windows across gaps hurt the laptop by about 0.5 W, more than 2 seed std (0.25 W). Per the plan, **gap-free windows become the default**. Part of the gain may come from the easier, gap-free test windows |

**Deployment detail: separate output tensors.** Giving the power and ON/OFF outputs their own int8 tensors lowers deployed
laptop MAE in 5/5 seeds at every precision (FP32 −0.21 ± 0.04 W, W8 −0.25, W4 −0.23, W2 −0.11 W) at a cost of 0.4 KB
of TFLite file. For the fridge it changes nothing, and for the rarely-ON lamp it raises MAE (MAE is not meaningful there).

## 3. What changed compared with week 2

* **The fridge deployment loss is smaller than one seed suggested:** FP32 → int8 costs + 12 % on average over 5 seeds
  (16.69 → 18.62 W), not + 33 % as with seed 0 alone. Neither activation-aware QAT (A4) nor separate output tensors remove it;
  reactive power (A3) makes it irrelevant by lowering the error overall.
* **Runs are reproducible within one Kaggle session but not across sessions:** re-running seed 0 with the same code
  gave laptop FP32 MAE 8.46 W instead of 8.14 W on 17 Dec (kettle and HTPC, not re-run, unchanged). The GPU assigned by
  Kaggle can differ between sessions. This confirms that all conclusions must rest on several seeds.

## 4. Checks to do before writing these results up

1. **The aggregate input is apparent power.** `results/meter_columns.csv` shows that UK-DALE house 1 meter 1 stores only
   `('power', 'apparent')`; the code takes it when no active power exists. The data card and Methods must say
   "aggregate apparent power S (meter 1, 6 s)". Reactive power for A3 comes from meter 54 (1 s mains with active and apparent power).
2. **A3 test windows.** A3 keeps only times where both meter 1 and meter 54 have data, so its test set may be slightly
   smaller than the main model's. Before claiming the fridge result, count the test windows of both (or evaluate both on the
   common windows) and confirm the always-OFF baseline MAE on the A3 test windows is close to 42.2 W.
3. **R1 test windows** are, by design, a subset of the main test windows; report R1 as "on gap-free windows".
4. Kettle and HTPC have one seed only; run them with seeds 1–4 for the final tables.

## 5. Decisions for the final model (proposal)

* Keep log1p input (A2) and the attention block only if the mentor prefers the published architecture; otherwise drop
  attention (A1: same accuracy, fewer parameters).
* Add reactive power as a second input channel where the meter provides it (A3), after check 2.
* Use gap-free windows (R1) and separate int8 output tensors in all final runs.
* Do not use activation-aware QAT (A4).
