# Self-check of my repository against the peer-review checklist (F3, I28)

**Repository:** https://github.com/temirbaevabermet/Research-Internship, branch `f3/i28`, checked 25 Dec 2026
(before tag `f3-w3`).

| # | Check | Result | Evidence | Fix |
|---|---|---|---|---|
| 1 | Fresh clone runs | Yes | New clone: `run_baselines.py`, `run_main.py`, `run_deploy.py` (config `ablation_a1.yaml`) and `check_data.py` finish without errors on a small test file; `make_stats.py` on the committed CSVs gives exactly the committed `ablation_stats.csv` | — |
| 2 | README is enough to run it | Yes | Structure, data, run commands for Kaggle and local, options | Added "Reproduce the statistics and figures" and "Results so far" |
| 3 | No data leakage | Yes | `results/checks.csv`: 38 PASS, 15 WARN (windows across gaps), 0 FAIL (time splits without overlap, mean/std from train only, windows inside their split, selection on validation) | — |
| 4 | Several seeds | Partly | Laptop, lamp, fridge: seeds 0–4 for the main model and all ablations. Kettle, HTPC and the Zhang baseline: seed 0 only | Run kettle and HTPC with seeds 1–4, or state the limitation in Methods (done) |
| 5 | Metrics match the proposal | Yes | Proposal: MAE, SAE, F1, precision, recall, MCC, Flash, SRAM, MACs, latency; all in `results/*.csv` | — |
| 6 | Baselines | Yes | `results/baseline.csv`: always-OFF, train mean, Seq2Point (Zhang 2018) | — |
| 7 | Figures made by scripts | Yes | fig2–fig5 and table2 by `scripts/make_figures.py`; fig_ablations by `make_stats.py`; earlier figures by the notebooks | — |
| 8 | Results files saved | Yes | Long-format CSVs with model, appliance, precision, metric, value, seed | — |
| 9 | Licence and data source | Partly → fixed | Data card had the source, licence and citation, but there was **no LICENSE file** | Added `LICENSE` (MIT) and a Licence section in README |
| 10 | No secrets or large files | Yes | No keys, tokens or passwords found; largest file well below 1 MB; `.gitignore` excludes `ukdale.h5`, data and model files | — |
| 11 | Claims match the numbers | Partly → fixed | Data card said the aggregate is active power, but meter 1 stores **apparent** power (`results/meter_columns.csv`) | Corrected `docs/data_card.md` and README; Methods already says apparent power |

**Other fixes:**
* `environment.yml`: added `scipy` (needed by `make_stats.py`).
* `notebooks/02-main.ipynb` is an older copy of `02_main.ipynb` (without the filled-in Notes): delete it.
