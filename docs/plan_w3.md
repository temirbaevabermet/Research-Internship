# Week 3 plan: ablations and robustness (F3, I28)

**Status:** draft for discussion with the mentor (Tauheed Khan). Agreed changes are recorded at the end.
**Base setting:** `configs/exp1.yaml` (quick mode, UK-DALE house 1, test month 15 Jun to 15 Jul 2013), main model
Seq2Point + temporal attention (13.8 k parameters), deployed as full-integer int8 TFLite.
**Reference results (Results v1, seed 0):** see `docs/results_v1.md`.

## Why these ablations

Results v1 left four open questions:

1. The laptop attention map is almost the same for ON and OFF windows and peaks at the window edges, so attention may not be needed.
2. The int8 input step is about 3 W at a 200 W base load; the log1p input scaling may matter for appliances below 50 W.
3. The 16 W lamp is not detected from active power (MCC ≤ 0.05).
4. For the fridge, most of the deployment loss comes from int8 activations (+33 % MAE already with 8-bit weights), which the current QAT does not model.

## Ablations

Each ablation changes **one** thing against the main model; everything else stays as in `configs/exp1.yaml`.

| ID | Change | Hypothesis | Appliances | Precisions | Pass if |
|---|---|---|---|---|---|
| **A1** | Remove temporal attention (use only the midpoint feature + global average) | Attention adds parameters but no accuracy: MAE and MCC do not get worse without it | all 5 | FP32, W4 QAT, W2 QAT (int8 TFLite) | mean MAE within ± 5 % of the main model and MCC difference < 0.02 → attention can be dropped |
| **A2** | Linear input scaling instead of log1p (standardised watts) | log1p gives finer int8 steps at low power, so it helps the laptop and lamp after deployment | laptop, lamp, fridge | FP32, W4 QAT, W2 QAT (int8 TFLite) | log1p has lower deployed MAE for laptop and lamp in ≥ 4 of 5 seeds |
| **A3** | Add reactive power Q as a second input channel (Q = √(S² − P²) from UK-DALE mains apparent power, if available for house 1) | Q separates a resistive lamp from other loads, so lamp MCC rises above 0.2 | lamp, laptop | FP32, W4 QAT | lamp MCC ≥ 0.2 (mean of 5 seeds) |
| **A4** | Activation-aware QAT: fake-quantise activations to int8 during QAT, not only weights | Most of the fridge loss after deployment disappears | all 5 | W8, W4, W2 QAT (int8 TFLite) | deployed fridge MAE within + 15 % of FP32 (now + 29 to + 50 %) |

**Robustness check R1 (not an ablation of the model):** `skip_windows_across_gaps: true`, because 15.3 % of laptop test
windows span a data gap. Pass if the laptop MAE and MCC change by less than the seed-to-seed standard deviation; otherwise
gap-free windows become the default for all later runs.

**Optional A5 (only if time allows):** mixed precision, first convolution and attention at 8 bits, the rest at 2 bits.

## Protocol

* **Seeds:** 0, 1, 2, 3, 4 for the main model and for every ablation (same seeds, so results can be paired).
* **Metrics:** MAE (W), SAE, F1, MCC on the test month; for deployed models also Flash (packed weights), peak activations.
* **Report:** mean ± standard deviation over seeds; for each ablation vs the main model, a paired Wilcoxon signed-rank test
  over the 5 seeds (with only 5 pairs the smallest possible p-value is 0.0625, so also report the number of seeds where
  the ablation is better and a bootstrap 95 % confidence interval of the difference over test days).
* **Always-OFF and train-mean baselines** stay in every table, so the laptop F1 (0.91 for "always ON") is never read alone.
* **Outputs:** `configs/ablation_a1.yaml` … `ablation_a4.yaml`, `results/ablation_a1.csv` … `ablation_a4.csv`,
  `results/main_5seeds.csv`, `notebooks/03_stats.ipynb`, figures made by `scripts/make_figures.py`.

## Code changes needed

| ID | Change in the code |
|---|---|
| A1 | `model.attention: false` in the config; `Seq2PointTA` replaces the attention context with the mean over time |
| A2 | `preprocessing.input_transform: linear` (already supported in `src/data.py`) |
| A3 | `src/data.py`: read `('power', 'apparent')` of the mains meter, compute Q, stack as a second input channel; `in_channels: 2` in the model and in `src/deploy.py`. First step: check whether house 1 mains has apparent power at all |
| A4 | `src/models.py`: optional int8 fake-quantisation of activations after each ReLU and of the input (`training.act_bits: 8`) |
| R1 | `preprocessing.skip_windows_across_gaps: true` (already supported) |

## Schedule

| Day | Work |
|---|---|
| Mon 21 Dec | This plan; agree it with the mentor |
| Tue 22 Dec | Code for A1, A3, A4; check apparent power for A3; start 5-seed runs of the main model |
| Wed 23 Dec | Run A1–A4 and R1 with 5 seeds (Kaggle, background runs); start statistics notebook; peer review swap |
| Thu 24 Dec | Statistics, final figures by script, Methods draft (D7, D8) |
| Fri 25 Dec | Peer-review checklist (D9), Weekly Report 3, tag f3-w3 |

## Risks

* **Compute:** 5 seeds × (main + 4 ablations + R1) × 5 appliances is about 150 trainings, plus QAT runs. Kaggle gives about
  30 GPU hours a week, so runs go in background versions, one ablation per version. If time runs short: A2 and A3 only on
  the appliances listed above, A5 dropped.
* **A3 may be impossible** if house 1 mains has no apparent power in the HDF5 file; then A3 is reported as "not possible
  with this data" and the lamp remains a stated limitation.
* **Five seeds give low statistical power;** conclusions are worded as "consistent across seeds" rather than "significant".

## Agreed with the mentor

* Date:
* Changes:
