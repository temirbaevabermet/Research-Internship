# Baseline results (D3), F3 / I28

Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed 0. Source: `results/baseline.csv`, `notebooks/01_baseline.ipynb`.
Main model column: Seq2Point + temporal attention, FP32, from the earlier project report (same splits; single run).

## MAE (W), lower is better

| Appliance | Always OFF | Train mean | Seq2Point, Zhang 2018 (10.2 M params) | Main model (13.8 k params) |
|---|---|---|---|---|
| Kettle | 9.69 | 23.50 | 3.88 | 3.84 |
| Fridge | 42.22 | 45.92 | **14.04** | 17.19 |
| Home-theatre PC | 12.56 | 18.39 | **8.66** | 9.30 |
| Laptop | 19.20 | 11.29 | 8.38 | **7.89** |
| Living-room lamp | **0.72** | 2.58 | 2.29 | 1.74 |

## F1 of ON/OFF state, higher is better

| Appliance | Always OFF | Train mean | Seq2Point, Zhang 2018 |
|---|---|---|---|
| Kettle | 0.00 | 0.00 | 0.913 |
| Fridge | 0.00 | 0.00 | 0.875 |
| Home-theatre PC | 0.00 | 0.00 | 0.687 |
| Laptop | 0.00 | **0.911** | 0.907 |
| Living-room lamp | 0.00 | 0.00 | 0.098 |

## What the baselines show

1. **The small main model is competitive with the 740× larger reference.** It matches Zhang on the kettle (3.84 vs 3.88 W),
   is better on the laptop (7.89 vs 8.38 W) and lamp, and is worse on the fridge (17.19 vs 14.04 W) and home-theatre PC
   (9.30 vs 8.66 W).
2. **F1 alone is misleading for the laptop.** In the test month the laptop is ON about 84 % of the time, so a constant
   train-mean prediction (above the 10 W threshold) is "always ON" and already reaches F1 0.911, higher than Zhang (0.907).
   The laptop result must be judged against this baseline, and a metric that rewards correct OFF detection
   (Matthews correlation coefficient, MCC, or balanced accuracy) will be added in week 2.
3. **MAE alone is misleading for the lamp.** The lamp is rarely on in summer, so predicting 0 W gives the lowest MAE (0.72 W);
   every model is worse on MAE. Zhang's F1 is only 0.10, so the lamp is not detected from active power by either model.
   This supports the ablation with reactive power planned for week 3.
4. Results are from one seed; differences of a few tenths of a watt need the 5-seed runs of week 3 before any claim.
