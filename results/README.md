# Results

Every file in this folder is written by `provesmall_pipeline.ipynb`. Re-running the notebook overwrites them.

| File | Contents | In the paper |
|---|---|---|
| `selected_buildings.csv` | The 150 selected buildings: ID, site, type, 2016-to-2017 change, flag for changes over 50% | Table I, Section III |
| `table3_accuracy.csv` | Median MAE, RMSE, CV(RMSE), NMBE and Guideline 14 pass rate per model | Table III |
| `accuracy_by_building.csv` | The same measures for every building | |
| `predictions_2017.csv` | Hourly 2017 load and TOWT and LightGBM predictions (about 100 MB, not uploaded; the notebook regenerates it) | Fig. 1 |
| `savings_estimates_TOWT.csv`, `savings_estimates_LightGBM.csv` | Yearly saving estimate for every building and injected saving | |
| `halfsplit_detection.csv` | Detection rates, margin and MRDS, half-split margin (finite-sample and plain quantile; all buildings and without the 3 flagged) | Table IV (half-split columns) |
| `loo_detection_ci.csv` | Detection rates with 90% bootstrap intervals, leave-one-out margin (`bootstrap = recalibrated`: margins re-estimated in each resample, as in the paper; `conditional`: margins held fixed) | Table IV (leave-one-out columns), Fig. 2 |
| `loo_mrds_bootstrap.csv` | Point MRDS and how often each MRDS value occurs across bootstrap resamples | Section V-C |
| `method_comparison.csv` | Within-year vs half-split vs leave-one-out margins: false savings, detection at 20%, MRDS | Table V |
| `cv_predictions_2016.csv` | Out-of-sample 2016 predictions used for the within-year margin (about 100 MB, not uploaded) | |
| `site_results_loo.csv` | Detection by site (Rat, Fox, Bear) with 90% intervals | Table VI |
| `leave_one_site_out.csv` | Margin from two sites applied to the third | Table VI |
| `upgrade_shapes.csv` | Uniform, occupied-hour and HVAC-weighted savings with the same yearly kWh | Section V-F |
| `upgrade_shape_shortfall.csv` | For each shape and saving level: buildings where the hourly cut was capped at the load, and the mean and largest shortfall from the target | Section V-F |
| `run_summary.json` | Filter counts, flagged buildings, order statistics, temperature-peak hour per site | |
| `figures/fig1_week_office.png`, `figures/fig2_detection_curve.png` | Figures 1 and 2 | Figs. 1-2 |
