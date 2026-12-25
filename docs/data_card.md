# Data card: UK-DALE house 1 (F3, I28)

## Source
- **Dataset:** UK-DALE (UK Domestic Appliance-Level Electricity), Kelly and Knottenbelt, *Scientific Data* 2, 150007 (2015), doi:10.1038/sdata.2015.7
- **File used:** `ukdale.h5`, NILMTK-format HDF5 copy from Zenodo record 13917372 ("Processed NILM Datasets for Research: IAWE, REDD, and UKDALE")
- **Link:** https://zenodo.org/records/13917372
- **Licence:** CC BY 4.0 (cite the UK-DALE paper and the Zenodo record)
- **Where the file lives:** Kaggle / Google Drive only. It is **not** in this repository (about 3.3 GB).

## Content
- 5 UK homes; this project uses **house 1** only.
- Whole-house (mains) power and sub-metered appliances. Appliance meters report about every 6 s.
- Read with pandas/PyTables from `/building1/elec/meter<N>`, averaged onto a 6 s grid; gaps up to 30 s forward-filled.
- **Aggregate input = apparent power.** Meter 1 (whole house, 6 s) stores only `('power', 'apparent')`
  (see `results/meter_columns.csv`); the code uses it because no active power exists for this meter.
  Appliance meters store active power.
- **Reactive power (ablation A3)** comes from meter 54, the 1 s mains record with both active power P and apparent
  power S: Q = sqrt(max(S^2 - P^2, 0)), averaged onto the same 6 s grid.

## Appliances used

Period inspected: 2013-01-01 to 2014-05-01 (about 485 days). Numbers from `results/data_stats.csv`.

| Appliance | Meter | Role | ON threshold (W) | Median ON power (W) | p95 ON power (W) | ON hours | ON share of recorded time (%) | Coverage (%) | Longest gap (h) |
|---|---|---|---|---|---|---|---|---|---|
| Aggregate (mains) | 1 | model input | n/a | 237 (median of all samples) | 730 (p95 of all samples) | n/a | n/a | 94.8 | 273.8 |
| Kettle | 10 | high-power reference | 1000 | 2,347 | 2,406 | 55 | 0.6 | 94.1 | 174.1 |
| Fridge | 12 | mid-power reference | 50 | 88 | 103 | 3,957 | 41.3 | 95.7 | 174.1 |
| Home-theatre PC | 9 | reference | 15 | 68 | 78 | 2,164 | 22.4 | 96.0 | 174.1 |
| Laptop | 4 | low-power target | 10 | 20 | 37 | 1,676 | 61.8 | **25.0** | 274.6 |
| Living-room lamp | 19 | low-power target | 4 | 16 | 18 | 833 | 9.3 | 98.7 | 26.7 |
| Broadband router | 18 | candidate low-power target (extension) | 1 | 6 | 6 | 9,612 | 100.0 | 95.9 | 174.1 |
| Tablet charger | 27 | candidate low-power target (extension) | 2 | 5 | 9 | 75 | 1.2 | 76.2 | 839.7 |

**How coverage is computed:** 100 × (1 − total gap time / time between first and last reading), where a gap is more than 30 s without a reading. Readings arrive every 6–7 s on average (not exactly 6 s), so counting samples × 6 s would underestimate coverage (for example 80.8 % instead of 94.1 % for the kettle).

The lamp meter starts on 2013-02-12 and the tablet-charger meter on 2013-03-12, so their spans are shorter.

## Findings from the exploration

1. **Four appliances are below 50 W:** laptop (20 W), lamp (16 W), router (6 W) and tablet charger (5 W). The home-theatre PC is not low-power (68 W), so it stays a reference.
2. **The laptop meter is the main data risk.** It has readings for only about 25 % of the period (8,704 h of gaps), so its training and test sets are much smaller than for other appliances. When it is recorded, the laptop is on 62 % of the time.
3. **The router is always on** (6 W, ON in 100 % of samples). It has no ON/OFF events, so F1 is meaningless and it merges with the base load. It is **not a good NILM target**; at most an "always-on" baseline.
4. **The tablet charger is rare and tiny:** 5 W, only 75 ON hours (1.2 %), and the meter has an 840-hour gap. It is a hard but useful extension target; check which months have ON periods before choosing splits.
5. **Shared gaps of 174.1 h** appear on mains and most sub-meters at once: a whole-system outage of about 7 days. Splits should avoid that week or accept missing windows.
6. Kettle (0.6 % ON) and tablet charger are strongly imbalanced, so the ON/OFF loss needs positive-class weighting.

## Splits (by time, no overlap)

| Split | Quick mode | Full-length mode |
|---|---|---|
| Train | 2013-03-01 to 2013-06-01 | 2013-01-01 to 2014-01-01 |
| Validation | 2013-06-01 to 2013-06-15 | 2014-01-01 to 2014-02-01 |
| Test | 2013-06-15 to 2013-07-15 | 2014-02-01 to 2014-05-01 |

Normalisation statistics (mean, std of log1p input) are computed on the training split only.

## Limitations
- One house only: results may not hold for other homes (house 2 test is planned in the extension).
- The laptop meter covers only about 25 % of the period, so its test set is shorter than for other appliances and its results are less certain.
- The living-room lamp is a flat step of about 16 W; house 1 has many other lights of similar power, so active power alone may not identify it.
- 6 s resolution: the 10 kHz waveform is not available for the sub-meters, so harmonic features cannot be computed per appliance from this file.
- ON thresholds are chosen by hand. The router threshold (1 W) is below its constant 6 W draw, so it is always "on"; the tablet-charger threshold (2 W) should be checked on the plot.
