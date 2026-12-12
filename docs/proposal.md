# F3 proposal: sub-byte quantised Seq2Point NILM on embedded smart meters

**Intern:** Temirbaeva Bermet (I28) · **Task:** F3 · **Mentor:** Tauheed Khan · **Version:** v1, 11 Dec 2026

## Research question
Can sub-byte quantised sequence-to-point networks disaggregate low-power appliances (< 50 W) on embedded smart meters?

## Motivation and gap
NILM estimates each appliance's power from the single aggregate signal of the house meter. Deep models such as Seq2Point
(Zhang et al., 2018) are accurate but large and run on servers, which costs bandwidth and exposes household data. Edge-NILM work
on microcontrollers uses handcrafted features and classifiers (Tabanelli et al., 2022), and quantisation studies stop at int8
(Jacob et al., 2018). **No study tests Seq2Point with 4-bit and 2-bit weights on appliances below 50 W after full-integer
deployment on a microcontroller.**

## Hypotheses
- **H1:** With quantisation-aware training (QAT), 4-bit weights keep accuracy for a detectable < 50 W appliance: MAE rises by ≤ 15 %
  and F1 falls by ≤ 0.05 compared with FP32, and the model still beats the trivial baselines (always-OFF, train mean).
- **H2:** Post-training quantisation (PTQ) to 2 bits breaks the models; QAT recovers most of the loss.
- **H3:** Every quantised model fits an STM32H7 (≤ 512 KB SRAM, ≤ 2 MB Flash) with < 10 ms per inference against a 6 s budget.

## Data
UK-DALE house 1 (Kelly & Knottenbelt, 2015), NILMTK-format HDF5 from Zenodo 13917372 (CC BY 4.0), 6 s resolution.
Targets: laptop (median ON 20 W), living-room lamp (16 W); references: kettle (2,347 W), fridge (88 W), home-theatre PC (68 W).
Splits by time, no overlap: train 1 Mar–1 Jun 2013, validation 1–15 Jun, test 15 Jun–15 Jul 2013 (full run: 2013 / Jan 2014 / Feb–Apr 2014).

## Method
Seq2Point CNN with temporal attention (13.8 k parameters), input 199 samples of log1p-scaled aggregate power, outputs power and
ON/OFF. Weights quantised to 8, 4 and 2 bits by PTQ and QAT; models converted to full-integer TFLite for TFLite Micro.
Baselines: always-OFF, training mean, and the original Seq2Point of Zhang et al. (FP32, no attention, 10.2 M parameters).
First baseline run: laptop MAE 8.38 W with Zhang vs 7.89 W with the main model; a constant "always ON" prediction already gives
laptop F1 0.91, and for the lamp predicting 0 W gives the lowest MAE (0.72 W).

## Metrics
MAE (W), SAE, F1 / precision / recall and MCC of ON/OFF state (MCC because F1 is high for always-ON loads);
Flash (KB), peak activation SRAM (KB), MACs, latency.
5 seeds per configuration from week 3; mean ± std and paired tests.

## Risks and mitigation
| Risk | Mitigation |
|---|---|
| Laptop meter covers only ~25 % of the period, so its test set is small | report test hours; bootstrap confidence intervals; full-length run in extension |
| Lamp (flat 16 W step, many similar lights) may be undetectable from active power | report F1 next to MAE; try reactive power as extra input (ablation) |
| No STM32H7 board available | memory from TFLite files and TFLM arena; latency on Raspberry Pi 4 or estimated |
| Kaggle/Colab GPU time limits | quick mode first; cache dataset on Drive |

## Timeline
| Week | Work |
|---|---|
| 1 (7–11 Dec) | Setup, literature, data card, proposal, baselines |
| 2 (14–18 Dec) | Config + code in modules; main model FP32; PTQ/QAT at W8/W4/W2; int8 TFLite; Results v1 |
| 3 (21–25 Dec) | Ablations (attention, input scaling, reactive power, mixed precision), 5 seeds, statistics, figures, Methods |
| 4 (28 Dec–1 Jan) | 1,500-word section, poster, 8-min talk, release v1.0, handover |
| 5–8 (extension) | Full-length run, more < 50 W targets, house 2 test, on-device latency, manuscript |
