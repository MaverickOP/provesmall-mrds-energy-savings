# ProveSmall: Proving Small Energy Savings with Uncertainty-Aware ML Baselines

Code for the paper *"Proving Small Energy Savings: Uncertainty-Aware Machine Learning Baselines for Settling Energy Performance Contracts"* (Goa Institute of Management, Big Data Analytics, 2026).

## What this does

In an energy performance contract, savings cannot be metered. They are estimated as the gap between a baseline model's prediction and the actual meter reading. This project asks how small a saving each baseline can prove without billing for savings that do not exist.

We train on 2016 hourly meter data for 150 buildings, predict 2017, inject known savings (0-30%) into the 2017 readings, and measure the **Minimum Reliably Detectable Savings (MRDS)**: the smallest saving detected in at least 80% of buildings while falsely claiming a saving in at most 10% of buildings that made none.

Models compared: TOWT (the industry time-of-week and temperature regression) and LightGBM (one global gradient-boosted model).

## Data

Real hourly electricity from the Building Data Genome Project 2 (BDG2), sites Bear, Fox and Rat. See `data/README.md` for download instructions. Raw data is not stored in this repository.

- 456 of 534 buildings passed the quality filter (under 10% missing hours per year, no flat run longer than 7 days).
- 150 buildings were drawn in proportion to site and type with seed 42: Rat 84, Fox 39, Bear 27; education 65, public 30, assembly 22, office 14, other 11, lodging 8.
- Train on 2016, test on 2017. The list of selected buildings is in `results/selected_buildings.csv`.

## How to run

1. Download the data files into `data/`.
2. `pip install -r requirements.txt`
3. Open `notebooks/provesmall_pipeline.ipynb` and run all cells in order (Google Colab works).

All random steps use seed 42.

## Pipeline

1. Quality filter and selection of 150 buildings
2. Gap filling (up to 3 hours) and weather features (temperature, humidity derived from dew point, 24-hour mean temperature)
3. TOWT (one model per building) and LightGBM (one global model)
4. Simulated savings injected into the 2017 readings
5. Drift-aware margin from split conformal prediction across buildings
6. MRDS, sensitivity analysis and bootstrap intervals

## Results

### Forecast accuracy on 2017 (median across 150 buildings)

| Measure | TOWT | LightGBM |
|---|---|---|
| MAE (kWh) | 10.3 | 8.9 |
| RMSE (kWh) | 13.6 | 12.6 |
| CV(RMSE) | 24.3% | 21.3% |
| NMBE | 1.1% | 0.8% |
| Pass ASHRAE Guideline 14 | 61% | 67% |

LightGBM forecasts more accurately than TOWT.

### Detection rate D(s): share of buildings where the injected saving is detected

The margin comes from split conformal prediction across buildings, using the finite-sample quantile level so that false savings stay at or below 10%. This table uses 200 random half-splits of the 150 buildings.

| Injected saving | TOWT | LightGBM | TOWT (excl. 5 flagged) | LightGBM (excl. 5 flagged) |
|---|---|---|---|---|
| 0% (false savings) | 7.8% | 7.7% | 7.9% | 7.9% |
| 10% | 20.3% | 20.2% | 34.1% | 34.7% |
| 15% | 39.8% | 40.9% | 64.1% | 64.2% |
| 20% | 64.1% | 65.6% | 86.3% | 85.8% |
| 22.5% | 74.1% | 74.3% | 92.0% | 91.3% |
| 25% | 82.4% | 82.5% | 94.3% | 94.1% |
| Margin | 18.2% | 17.8% | 13.5% | 13.1% |
| **MRDS** | **25%** | **25%** | **20%** | **20%** |

"Flagged" means the 5 buildings whose average use changed by more than 50% between 2016 and 2017 (likely closures or meter changes).

### Detection rate with leave-one-out margins and bootstrap intervals (all 150 buildings)

Each building is judged against a margin built from the other 149 buildings. Intervals are 90% bootstrap intervals from 2,000 resamples of buildings.

| Injected saving | TOWT | LightGBM |
|---|---|---|
| 0% (false savings) | 9.3% (5.3-13.3) | 9.3% (5.3-13.3) |
| 10% | 26.7% (20.7-32.7) | 32.7% (26.7-38.7) |
| 15% | 54.7% (48.0-61.3) | 62.7% (56.0-68.7) |
| 20% | 83.3% (78.0-88.0) | 85.3% (80.7-90.0) |
| 22.5% | 91.3% (87.3-94.7) | 91.3% (87.3-94.7) |
| 25% | 92.7% (88.7-96.0) | 93.3% (90.0-96.7) |
| 30% | 97.3% (95.3-99.3) | 98.0% (96.0-100.0) |

MRDS at the point estimate is 20% for both models. How often each MRDS value appears across the bootstrap resamples:

| MRDS | TOWT | LightGBM |
|---|---|---|
| 20% | 57.7% | 64.7% |
| 22.5% | 9.4% | 2.4% |
| Undefined (false savings above 10% in that resample) | 33.0% | 33.0% |

Without the 5 flagged buildings, MRDS is 20% in 68.5% (TOWT) and 69.0% (LightGBM) of resamples, and undefined in about 31%.

### What the results show

- **A more accurate model did not lower MRDS.** LightGBM has lower forecast error, but the detection curves of the two models are almost identical.
- **MRDS is about 20% at the point estimate and 25% under the more conservative half-split margin.** It is not stable: the false-savings rate sits close to the 10% limit and its 90% interval (5-13%) crosses it, which is why MRDS is undefined in about a third of bootstrap resamples.
- **Natural year-to-year change
