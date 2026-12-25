# F3: Sub-byte quantised Seq2Point NILM on embedded smart meters

**Intern:** Temirbaeva Bermet (I28) · **Task:** F3 · **Mentor:** Tauheed Khan · **Branch:** `f3/i28`

**Research question:** Can sub-byte quantised sequence-to-point networks disaggregate low-power appliances (< 50 W)
on embedded smart meters?

## Repository structure

```
configs/exp1.yaml            frozen settings: splits, appliances, window, model, training, seeds, metrics
configs/ablation_a1..a4.yaml week-3 ablations (start from exp1.yaml with `base:` and change one setting each)
configs/robust_r1.yaml       robustness check: windows across data gaps removed
src/config.py                load the config, seeds and deterministic GPU settings
src/data.py                  UK-DALE download / reading (NILMTK HDF5) and seq2point windows
src/models.py                Seq2Point (Zhang 2018) baseline; Seq2Point + temporal attention with weight fake-quantisation
src/metrics.py               MAE, SAE, F1, precision, recall, MCC; long-format results CSV
src/train.py                 training and evaluation loops
src/deploy.py                PyTorch -> TensorFlow -> int8 TFLite; TFLite inference, memory and latency
scripts/run_baselines.py     always-OFF, train mean, Zhang 2018  -> results/baseline.csv
scripts/run_main.py          main model FP32, PTQ and QAT at W8/W4/W2 -> results/main.csv
scripts/run_deploy.py        int8 TFLite of the FP32 / QAT models: accuracy, Flash, activations -> results/deploy.csv
scripts/check_data.py        leakage and unit checks -> results/checks.csv
scripts/inspect_meters.py    columns of every meter; finds the meter with active + apparent power (A3)
scripts/make_results_v1.py   Results v1 table and figures -> results/results_v1.csv, figures/table1.*
notebooks/00_explore.ipynb   data exploration of UK-DALE house 1
notebooks/01_baseline.ipynb  first baseline run (week 1, before the code was split into src/)
notebooks/02_run_experiments.ipynb   runs the scripts on Kaggle / Colab
notebooks/02_main.ipynb      main experiment 1 (FP32) + comparison with baselines + attention plot
notebooks/03_main2_quant.ipynb       main experiment 2 (PTQ/QAT, int8 TFLite), checks, Results v1
notebooks/04_ablations.ipynb main model and ablations A1-A4, R1 with seeds 0-4 (week 3)
docs/                        literature, data card, proposal, baseline results
results/                     result CSVs (long format: task, model, appliance, precision, metric, value, seed)
figures/                     figures made from the CSVs
```

## Data

The aggregate input is the **apparent power** of meter 1 (the only quantity this meter stores); reactive power for
ablation A3 comes from meter 54. Details in `docs/data_card.md`.

UK-DALE (Kelly & Knottenbelt, 2015), NILMTK-format HDF5 from Zenodo record 13917372 (CC BY 4.0).
The file (about 3.3 GB) is downloaded automatically and is **not** stored in this repository.
See `docs/data_card.md`.

## How to run

Kaggle (GPU T4, Internet on) or Colab: open `notebooks/02_run_experiments.ipynb` and run all cells.

Locally:
```bash
conda env create -f environment.yml && conda activate nilm-f3
python scripts/run_baselines.py --config configs/exp1.yaml --seeds 0
python scripts/run_main.py      --config configs/exp1.yaml --seeds 0 --fp32-only
python scripts/run_main.py      --config configs/exp1.yaml --seeds 0 1 2 3 4
python scripts/run_deploy.py    --config configs/exp1.yaml --seed 0
python scripts/check_data.py    --config configs/exp1.yaml
python scripts/make_results_v1.py --seed 0
```
Options: `--mode full` (full-length splits), `--appliances laptop livingroom_lamp`, environment variable
`NILM_DATA_DIR` (where `ukdale.h5` is kept), `NILM_EPOCHS` (short test runs).

## Week-3 code changes

* Windows now have a channel axis, `XW` is (windows, channels, 199). `notebooks/01_baseline.ipynb` and
  `notebooks/02_main.ipynb` were run with the week-2 code (single-channel windows) and are kept as records of those runs.
* New options (defaults keep the exp1 behaviour): `model.attention`, `preprocessing.reactive_input`, `training.act_bits`,
  `model_name`. `run_deploy.py` also tests int8 models with separate power and ON/OFF output tensors (`int8_split`).

## Reproduce the statistics and figures

No GPU and no dataset are needed; both scripts read only the CSV files in `results/`:
```bash
python scripts/make_stats.py      # results/ablation_stats.csv, results/ablation_summary.csv, figures/fig_ablations.png
python scripts/make_figures.py    # figures/fig2..fig5, figures/table2_multiseed.md
```

## Results so far

* `docs/results_v1.md`: Results v1 (week 2, seed 0)
* `docs/results_w3.md`: main model and ablations with seeds 0-4 (week 3)
* `docs/methods.md`: Methods draft

## Reproducibility

* Splits are by time with no overlap; the input mean / std come from the training split only.
* `training.deterministic: true` makes two runs with the same seed give the same numbers on the same GPU.
* Every result row stores its seed; week 3 reports mean ± std over seeds 0–4.

## Licence

Code: MIT licence (`LICENSE`). Data: UK-DALE, CC BY 4.0 (Kelly & Knottenbelt, 2015; Zenodo record 13917372),
not redistributed here.
