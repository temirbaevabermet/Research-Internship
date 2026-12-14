# F3: Sub-byte quantised Seq2Point NILM on embedded smart meters

**Intern:** Temirbaeva Bermet (I28) · **Task:** F3 · **Mentor:** Tauheed Khan · **Branch:** `f3/i28`

**Research question:** Can sub-byte quantised sequence-to-point networks disaggregate low-power appliances (< 50 W)
on embedded smart meters?

## Repository structure

```
configs/exp1.yaml            frozen settings: splits, appliances, window, model, training, seeds, metrics
src/config.py                load the config, seeds and deterministic GPU settings
src/data.py                  UK-DALE download / reading (NILMTK HDF5) and seq2point windows
src/models.py                Seq2Point (Zhang 2018) baseline; Seq2Point + temporal attention with weight fake-quantisation
src/metrics.py               MAE, SAE, F1, precision, recall, MCC; long-format results CSV
src/train.py                 training and evaluation loops
scripts/run_baselines.py     always-OFF, train mean, Zhang 2018  -> results/baseline.csv
scripts/run_main.py          main model FP32, PTQ and QAT at W8/W4/W2 -> results/main.csv
notebooks/00_explore.ipynb   data exploration of UK-DALE house 1
notebooks/01_baseline.ipynb  first baseline run (week 1, before the code was split into src/)
notebooks/02_run_experiments.ipynb   runs the scripts on Kaggle / Colab
docs/                        literature, data card, proposal, baseline results
results/                     result CSVs (long format: task, model, appliance, precision, metric, value, seed)
figures/                     figures made from the CSVs
```

## Data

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
```
Options: `--mode full` (full-length splits), `--appliances laptop livingroom_lamp`, environment variable
`NILM_DATA_DIR` (where `ukdale.h5` is kept), `NILM_EPOCHS` (short test runs).

## Reproducibility

* Splits are by time with no overlap; the input mean / std come from the training split only.
* `training.deterministic: true` makes two runs with the same seed give the same numbers on the same GPU.
* Every result row stores its seed; week 3 reports mean ± std over seeds 0–4.
