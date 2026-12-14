# Baseline results (D3), F3 / I28

Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed 0, deterministic training (`training.deterministic: true`).
Source: `results/baseline.csv`, produced by `scripts/run_baselines.py --config configs/exp1.yaml --seeds 0`.
Main model column: Seq2Point + temporal attention, FP32, from the earlier project report (same splits, single run);
it is re-run from `scripts/run_main.py` on 16 Dec, which also gives its MCC.

## MAE (W), lower is better

| Appliance | Always OFF | Train mean | Seq2Point, Zhang 2018 (10.2 M params) | Main model (13.8 k params) |
|---|---|---|---|---|
| Kettle | 9.69 | 23.50 | 4.43 | **3.84** |
| Fridge | 42.22 | 45.92 | **14.47** | 17.19 |
| Home-theatre PC | 12.56 | 18.39 | **8.94** | 9.30 |
| Laptop | 19.20 | 11.29 | 8.19 | **7.89** |
| Living-room lamp | **0.72** | 2.58 | 2.07 | 1.74 |

## ON/OFF detection of Seq2Point (Zhang 2018)

| Appliance | F1 | MCC | Precision | Recall | F1 of train mean |
|---|---|---|---|---|---|
| Kettle | 0.913 | 0.913 | 0.915 | 0.911 | 0.000 |
| Fridge | 0.858 | 0.770 | 0.942 | 0.788 | 0.000 |
| Home-theatre PC | 0.695 | 0.636 | 0.646 | 0.752 | 0.000 |
| Laptop | 0.904 | **0.225** | 0.861 | 0.951 | **0.911** |
| Living-room lamp | 0.128 | 0.083 | 0.085 | 0.258 | 0.000 |

Always-OFF and train-mean predictions have MCC = 0 for every appliance (they never change state).

## What the baselines show

1. **The small main model is competitive with the 740× larger reference.** It is better on the kettle (3.84 vs 4.43 W),
   laptop (7.89 vs 8.19 W) and lamp (1.74 vs 2.07 W), and worse on the fridge (17.19 vs 14.47 W) and home-theatre PC
   (9.30 vs 8.94 W).
2. **MCC shows what F1 hides for the laptop.** The laptop is ON about 84 % of the test month, so a constant "always ON"
   prediction already reaches F1 0.911, higher than Zhang (0.904). MCC separates them: 0 for the constant prediction and
   only 0.225 for Zhang, which means the model rarely finds the OFF periods. For the kettle, F1 and MCC agree (0.913).
   From now on, laptop results are judged by MCC and MAE, not by F1 alone.
3. **MAE alone is misleading for the lamp.** The lamp is rarely on in summer, so predicting 0 W gives the lowest MAE (0.72 W);
   every model is worse. Zhang's F1 is 0.13 and MCC 0.08, so the lamp is not detected from active power.
   This supports the ablation with reactive power planned for week 3.
4. **Runs must be deterministic and repeated.** Three runs with seed 0 gave Zhang kettle MAE 3.88, 4.25 and 4.43 W
   (the first two without deterministic GPU settings, the third with the code moved to `src/`). This spread (about 0.5 W)
   is larger than some differences between models, so week 3 reports mean ± std over seeds 0–4 before any claim.
