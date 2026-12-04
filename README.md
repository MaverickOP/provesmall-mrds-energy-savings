# ProveSmall: Proving Small Energy Savings with Uncertainty-Aware ML Baselines

Code for the paper *"Proving Small Energy Savings: Uncertainty-Aware Machine Learning Baselines for Settling Energy Performance Contracts"* (Akash Phatangare, Raihan Sadiyal, Ratnalipi Swain; Goa Institute of Management, Big Data Analytics, 2026).

In an energy performance contract, savings cannot be metered. They are estimated as the gap between a baseline model's prediction and the actual meter reading. We ask how small a saving each baseline can prove without billing for savings that do not exist.

We train on 2016 hourly electricity data for 150 BDG2 buildings, predict 2017, inject known savings (0-30%) into the 2017 readings, and measure the **Minimum Reliably Detectable Savings (MRDS)**. MRDS is the smallest injected saving detected in at least 80% of buildings while the false-savings rate at 0% stays at or below 10%. The models compared are TOWT (the industry time-of-week and temperature regression, one model per building) and LightGBM (one global model).

## Repository contents

| File | What it is |
|---|---|
| `provesmall_pipeline.ipynb` | The full analysis, in run order (16 code cells) |
| `provesmall_pipeline.py` | The same code as a plain Python script |
| `requirements.txt` | Python packages and the versions used |
| `data/README.md` | Where the two input files come from |
| `results/` | Outputs written by the notebook (see `results/README.md`) |

## How to run

**Google Colab (easiest)**
1. Open `provesmall_pipeline.ipynb` in Colab.
2. Choose *Runtime → Run all*.

The notebook downloads the two BDG2 files into `data/` if they are not already there. It then writes every table and figure to `results/`. A full run takes a few minutes; the within-year cross-validation step (six model refits) takes the longest.

**Locally**
```bash
git clone https://github.com/MaverickOP/provesmall-mrds-energy-savings
cd provesmall-mrds-energy-savings
pip install -r requirements.txt
jupyter nbconvert --to notebook --execute provesmall_pipeline.ipynb   # or: python provesmall_pipeline.py
```

**Verified run.** The files in `results/` come from a full run of this notebook in a fresh Google Colab session (*Runtime → Run all*), and every table and figure in the paper matches them.

All random steps use seed 42. The data paths can be changed with the environment variables `PROVESMALL_DATA` (default `data`) and `PROVESMALL_OUT` (default `results`).

## Pipeline

| Cell | Step |
|---|---|
| 0 | Setup, settings, data download |
| 1 | Load electricity for Bear, Fox and Rat; quality filter (<10% missing hours per year, no flat or zero run longer than 7 days) |
| 2 | Select 150 buildings, stratified by site and type (seed 42) |
| 3 | Fill gaps of up to 3 hours |
| 4 | Weather: temperature, humidity from dew point (Magnus formula), 24-hour mean temperature; time-alignment check |
| 5 | Long table, calendar features (U.S. holidays), 2016/2017 split, flag buildings that changed by more than 50% |
| 6 | TOWT (per building) and LightGBM (600 trees, learning rate 0.05, 127 leaves, min. 50 samples per leaf, 0.8 row and column sampling) |
| 7 | Forecast accuracy on 2017 (MAE, RMSE, CV(RMSE), NMBE, ASHRAE Guideline 14) |
| 8 | Injected savings 0, 2, 5, 10, 15, 20, 22.5, 25, 27.5, 30% and the yearly saving estimate |
| 9 | Finite-sample conformal margin: the k-th smallest no-saving estimate, k = ceil(0.9(n+1)); k = 69 of 75 (half-split), 135 of 149 (leave-one-out) |
| 10 | Half-split margin, 200 random splits, with and without the 3 flagged buildings |
| 11 | Leave-one-out margins and 2,000 bootstrap resamples of buildings (margins held fixed, and recalibrated in each resample) |
| 12 | Within-year margin from 2016 out-of-sample errors (six 2-month blocks, weekly block bootstrap) |
| 13 | Site dependence: results by site and leave-one-site-out calibration |
| 14 | Upgrade-shaped savings (occupied hours, HVAC-weighted) with the same yearly kWh as the uniform cut, and the shortfall where an hourly cut is capped at the load |
| 15 | Figures 1 and 2 |

## Data

Building Data Genome Project 2 (BDG2), https://github.com/buds-lab/building-data-genome-project-2. We use the cleaned electricity file and the weather file, sites Bear, Fox and Rat. The raw data is not stored here; see `data/README.md`.

## License

Code: see `LICENSE`. BDG2 data is subject to its own license (see the BDG2 repository).
