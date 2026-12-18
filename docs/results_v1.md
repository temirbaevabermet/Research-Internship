# Results v1 (D4), F3 / I28

Test month 15 Jun to 15 Jul 2013, UK-DALE house 1, seed 0, deterministic training, quick mode.
Sources: `results/results_v1.csv` (all numbers), `results/main.csv` (PyTorch), `results/deploy.csv` (TFLite),
`results/checks.csv` (data checks), `figures/table1.md`, `figures/fig_precision_tradeoff.png`.
Produced by `notebooks/03_main2_quant.ipynb` (scripts `run_main.py`, `run_deploy.py`, `check_data.py`, `make_results_v1.py`).

## 1. Weight quantisation in PyTorch: PTQ vs QAT (MAE in W, lower is better)

| Appliance | FP32 | W8 PTQ | W8 QAT | W4 PTQ | W4 QAT | W2 PTQ | W2 QAT | Always OFF |
|---|---|---|---|---|---|---|---|---|
| Kettle | 3.87 | 3.86 | 3.67 | 5.63 | 3.96 | 9.64 | 5.61 | 9.69 |
| Fridge | 16.62 | 16.78 | 16.79 | 19.24 | 17.33 | 68.90 | 21.41 | 42.22 |
| HTPC | 9.71 | 9.70 | 9.55 | 9.89 | 9.84 | 12.18 | 9.78 | 12.56 |
| Laptop | 8.14 | 8.16 | 8.43 | 8.30 | 8.34 | 16.50 | 8.74 | 19.20 |
| Lamp | 1.41 | 1.37 | 2.35 | 1.51 | 2.17 | 0.72 | 2.00 | 0.72 |

* **8 bit:** PTQ is enough; MAE stays within 0.2 W of FP32 for every appliance.
* **4 bit:** PTQ starts to hurt (kettle 3.87 → 5.63 W, fridge 16.62 → 19.24 W); QAT brings it back close to FP32 (3.96 and 17.33 W).
* **2 bit:** PTQ breaks the models. The kettle model (MAE 9.64 W, F1 0.01) and the lamp model (exactly the always-OFF result)
  stop predicting ON, and fridge MAE rises to 68.9 W. QAT recovers most of it: kettle 5.61 W, fridge 21.41 W, laptop 8.74 W
  (FP32 8.14 W). **This supports hypothesis H2.**

## 2. Deployed models: full-integer int8 TFLite (int8 activations), change vs FP32

| Appliance | FP32 → int8 | W8 QAT | W4 QAT | W2 QAT |
|---|---|---|---|---|
| Kettle | 3.92 W (+1 %) | 3.76 W (−3 %) | 3.96 W (+2 %) | 5.62 W (+45 %) |
| Fridge | 22.10 W (+33 %) | 22.58 W (+36 %) | 21.36 W (+29 %) | 24.88 W (+50 %) |
| HTPC | 10.30 W (+6 %) | 10.11 W (+4 %) | 10.61 W (+9 %) | 9.69 W (0 %) |
| Laptop | 8.39 W (+3 %), MCC 0.148 | 8.71 W (+7 %), MCC 0.230 | 8.77 W (+8 %), MCC 0.240 | 8.64 W (+6 %), MCC 0.245 |
| Lamp | 1.16 W, MCC 0.031 | 2.31 W, MCC 0.009 | 2.12 W, MCC 0.053 | 1.89 W, MCC −0.027 |

FP32 reference (float32 TFLite = PyTorch FP32): kettle 3.87, fridge 16.62, HTPC 9.71, laptop 8.14 W (MCC 0.244), lamp 1.41 W (MCC 0.047).
TensorFlow and PyTorch outputs differ by at most 1.1e-5, so the conversion is exact before quantisation.

* **Laptop (< 50 W, H1):** every deployed QAT model is within the criterion: MAE +6 to +8 % (≤ 15 %), F1 −0.01 to −0.02 (≤ 0.05),
  MCC 0.23–0.25 (FP32 0.244), and better than always-OFF (19.2 W) and train mean (11.3 W). **2-bit weights are enough for the laptop.**
  But ON/OFF detection is weak already in FP32 (MCC 0.24), so this shows that quantisation does not make it worse, not that the
  laptop is detected well.
* **Laptop, FP32 → int8 without QAT:** MAE +3 % but MCC drops from 0.244 to 0.148. QAT models keep MCC, so QAT also helps
  when weights stay at 8 bit.
* **Lamp (< 50 W):** not detected by any model (MCC ≤ 0.05, always-OFF has the best MAE). H1 cannot be tested on the lamp.
* **Fridge:** the main loss comes from **int8 activations**, not from the weight bits: FP32 → int8 already costs +33 %,
  and the 8-bit QAT model is no better (+36 %). QAT trains with float activations; adding activation fake-quantisation to QAT
  is a candidate fix (week 3).
* **Kettle:** W4 is free (+2 %), W2 costs +45 %.
* **Input resolution:** one int8 input step corresponds to about **3 W** at a 200 W base load (log1p input), so a 16 W lamp step
  is only about 5 input levels.

## 3. Memory and compute (per appliance model)

| | FP32 | W8 | W4 | W2 |
|---|---|---|---|---|
| Weights, packed at the bit-width (KB) | 54.4 | 14.6 | 7.9 | 4.6 |
| Peak activations (KB) | 19.4 (float) | 4.85 | 4.85 | 4.85 |
| TFLite file (KB) | 59.4 | 24.3 | 24.3 | 24.3 |

* MACs per inference: 666,016. CPU latency of the TFLite model on the Kaggle CPU: about 0.04 ms (not an MCU measurement).
* The TFLite file stays 24.3 KB at W4 and W2 because TFLite stores weights as int8; the 7.9 / 4.6 KB need packed sub-byte kernels.
* All models fit easily in an STM32H7 (512 KB SRAM, 2 MB Flash): even five appliance models at W2 need about 23 KB of weights.
  **H3 holds for memory**; latency on the MCU still has to be measured.

## 4. Leakage and unit checks (`results/checks.csv`): 0 FAIL

* PASS: time splits ordered and not overlapping (checked in UTC); input mean/std from train only (3.351 / 0.592, all splits
  would give 3.313 / 0.575); every window inside its split; aggregate and appliance values in watts (median aggregate 229–323 W,
  median ON power between threshold and cap); < 0.05 % of samples above the cap or above the aggregate; model selection on
  validation only.
* WARN: windows that span a time gap: 2–6 % in most splits, **15.3 % of laptop test windows**. These windows join data from
  before and after a gap. To check in week 3: re-run with `skip_windows_across_gaps: true` and see if the laptop result changes.

## 5. Other observations

* Determinism works: the FP32 run of 17 Dec gives exactly the same numbers as the run of 16 Dec (kettle MAE 3.866198 W).
* All results are one seed; week 3 repeats them with seeds 0–4 and reports mean ± std.
