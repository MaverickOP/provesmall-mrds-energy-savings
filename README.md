# ProveSmall: Proving Small Energy Savings with Uncertainty-Aware ML Baselines

Code for the paper *"Proving Small Energy Savings: Uncertainty-Aware Machine Learning
Baselines for Settling Energy Performance Contracts"* (Goa Institute of Management,
Big Data Analytics, 2026).

## What this does
In an energy performance contract, savings cannot be metered. They are estimated as the gap
between a baseline model's prediction and the actual meter reading. This project asks how small
a saving each baseline can prove, without billing for savings that do not exist.

We train on 2016 hourly meter data for 150 buildings, predict 2017, inject known savings
(0-30%) into the 2017 readings, and measure the **Minimum Reliably Detectable Savings (MRDS)**:
the smallest saving detected in at least 80% of buildings while falsely claiming a saving in
at most 10% of buildings with none.

Models compared: TOWT (industry regression) and LightGBM (global gradient boosting).

## Data
Real hourly electricity from the Building Data Genome Project 2 (BDG2), sites Bear, Fox and Rat.
See `data/README.md` for download instructions. Raw data is not stored in this repository.

## How to run
1. Download the data files into `data/`.
2. `pip install -r requirements.txt`
3. Open `notebooks/provesmall_pipeline.ipynb` and run all cells in order (Colab works).
All random steps use seed 42.

## Pipeline
1 quality filter -> 2 select 150 buildings -> 3 gap filling -> 4 weather features ->
5 TOWT and LightGBM -> 6 simulated savings -> 7 drift-aware conformal margin ->
8 MRDS -> 9 sensitivity (non-routine changes) -> 10 bootstrap intervals.

## Key results
<fill in from your final tables: forecast accuracy, margins, MRDS, bootstrap stability>

## Limitations
Savings are simulated. One year, three sites, mostly university and public buildings.
Raw BDG2 cleaned files were used, not the NREL BuildingsBench copy. Humidity was derived
from dew-point temperature.

## Authors
Akash Phatangare, Raihan Sadiyal, Ratnalipi Swain. Goa Institute of Management.

## License
MIT
