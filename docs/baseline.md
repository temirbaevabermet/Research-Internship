# Baseline results (D3), F3 / I28

Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed 0. Source: `results/baseline.csv`, `notebooks/01_baseline.ipynb`.
Main model column: Seq2Point + temporal attention, FP32, from the earlier project report (same splits; single run).

## MAE (W), lower is better

| Appliance | Always OFF | Train mean | Seq2Point, Zhang 2018 (10.2 M params) | Main model (13.8 k params) |
|---|---|---|---|---|
| Kettle | 9.69 | 23.50 | 4.25 | **3.84** |
| Fridge | 42.22 | 45.92 | **14.20** | 17.19 |
| Home-theatre PC | 12.56 | 18.39 | **8.52** | 9.30 |
| Laptop | 19.20 | 11.29 | 8.29 | **7.89** |
| Living-room lamp | **0.72** | 2.58 | 2.45 | 1.74 |

## F1 of ON/OFF state, higher is better

| Appliance | Always OFF | Train mean | Seq2Point, Zhang 2018 |
|---|---|---|---|
| Kettle | 0.00 | 0.00 | 0.916 |
| Fridge | 0.00 | 0.00 | 0.867 |
| Home-theatre PC | 0.00 | 0.00 | 0.687 |
| Laptop | 0.00 | **0.911** | 0.909 |
| Living-room lamp | 0.00 | 0.00 | 0.081 |

## What the baselines show

1. **The small main model is competitive with the 740× larger reference.** It is better on the kettle (3.84 vs 4.25 W),
   laptop (7.89 vs 8.29 W) and lamp (1.74 vs 2.45 W), and worse on the fridge (17.19 vs 14.20 W) and home-theatre PC
   (9.30 vs 8.52 W).
2. **F1 alone is misleading for the laptop.** In the test month the laptop is ON about 84 % of the time, so a constant
   train-mean prediction (above the 10 W threshold) is "always ON" and already reaches F1 0.911, higher than Zhang (0.909).
   The laptop result must be judged against this baseline, and a metric that rewards correct OFF detection
   (Matthews correlation coefficient, MCC, or balanced accuracy) will be added in week 2.
3. **MAE alone is misleading for the lamp.** The lamp is rarely on in summer, so predicting 0 W gives the lowest MAE (0.72 W);
   every model is worse on MAE. Zhang's F1 is only 0.08, so the lamp is not detected from active power by either model.
   This supports the ablation with reactive power planned for week 3.
4. **Results change between runs even with the same seed.** Two runs of this notebook with seed 0 gave kettle MAE 3.88 and
   4.25 W, fridge 14.04 and 14.20 W, lamp F1 0.098 and 0.081, because GPU (cuDNN) training is not deterministic. Differences
   of a few tenths of a watt therefore need the 5-seed runs of week 3 (mean ± std) before any claim; from week 2,
   `torch.backends.cudnn.deterministic = True` is set.
