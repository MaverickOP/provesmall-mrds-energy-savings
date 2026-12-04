# Input data

The notebook needs two files from the Building Data Genome Project 2 (BDG2) repository,
https://github.com/buds-lab/building-data-genome-project-2:

| File here | Path in the BDG2 repository |
|---|---|
| `data/electricity_cleaned.csv` | `data/meters/cleaned/electricity_cleaned.csv` |
| `data/weather.csv` | `data/weather/weather.csv` |

The first cell of the notebook downloads both automatically if they are missing. The BDG2 files are stored with Git LFS, so to download them by hand use the "Download" button on each file's GitHub page, or `git lfs pull` after cloning the BDG2 repository.

Only the sites Bear, Fox and Rat are used. The weather file has air and dew-point temperature; relative humidity is computed from them with the Magnus formula.

Reference: C. Miller et al., "The Building Data Genome Project 2, energy meter data from the ASHRAE Great Energy Predictor III competition," Scientific Data 7, 368 (2020).
