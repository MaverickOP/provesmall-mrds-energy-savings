# %% [markdown]
# # ProveSmall: final pipeline
# Proving small energy savings with uncertainty-aware baselines (TOWT vs LightGBM) on BDG2.
#
# Inputs (from the BDG2 GitHub repository, https://github.com/buds-lab/building-data-genome-project-2):
# * `data/electricity_cleaned.csv`  (data/meters/cleaned/electricity_cleaned.csv)
# * `data/weather.csv`              (data/weather/weather.csv)
#
# Every table and figure in the final paper is written to `results/`. Run all cells in order.
# All random steps use seed 42.

# %%
# 0. Setup
import os, math, json, time
import numpy as np
import pandas as pd
import holidays
import lightgbm as lgb

DATA = os.environ.get("PROVESMALL_DATA", "data")
OUT = os.environ.get("PROVESMALL_OUT", "results")
os.makedirs(f"{OUT}/figures", exist_ok=True)
SITES = ["Bear", "Fox", "Rat"]
SEED = 42
ALPHA = 0.10                    # false-savings limit and conformal miscoverage
DETECT = 0.80                   # detection target for MRDS
SAV = [0, .02, .05, .10, .15, .20, .225, .25, .275, .30]
N_SPLIT, N_BOOT = 200, 2000
LGB_PARAMS = dict(n_estimators=600, learning_rate=.05, num_leaves=127, min_child_samples=50,
                  subsample=.8, subsample_freq=1, colsample_bytree=.8, random_state=SEED, verbose=-1)
# Download the two BDG2 input files if they are not already in DATA (works in Google Colab).
BDG2 = "https://media.githubusercontent.com/media/buds-lab/building-data-genome-project-2/master/data/"
os.makedirs(DATA, exist_ok=True)
for fname, path in (("electricity_cleaned.csv", "meters/cleaned/electricity_cleaned.csv"),
                    ("weather.csv", "weather/weather.csv")):
    if not os.path.exists(f"{DATA}/{fname}"):
        import urllib.request
        print("downloading", fname, "...")
        urllib.request.urlretrieve(BDG2 + path, f"{DATA}/{fname}")
T0 = time.time()
def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

# %%
# 1. Load electricity for the three sites and apply the quality filter
elec = pd.read_csv(f"{DATA}/electricity_cleaned.csv", index_col="timestamp", parse_dates=True)
elec = elec[[c for c in elec.columns if c.split("_")[0] in SITES]]
e16, e17 = elec.loc["2016"], elec.loc["2017"]

def longest_flat(s):
    s = s.dropna()
    if s.empty:
        return 10**9
    return s.groupby((s != s.shift()).cumsum()).size().max()   # longest run of identical values (incl. zeros)

keep = [b for b in elec.columns
        if e16[b].isna().mean() < .10 and e17[b].isna().mean() < .10
        and longest_flat(e16[b]) <= 168 and longest_flat(e17[b]) <= 168]
log("passed quality:", len(keep), "of", len(elec.columns))

# %%
# 2. Select 150 buildings, stratified by site x type (largest-remainder allocation)
def tgroup(c):
    t = c.split("_")[1].lower()
    return t if t in ["education", "public", "assembly", "office", "lodging"] else "other"

info = pd.DataFrame({"building_id": keep})
info["site"] = info.building_id.str.split("_").str[0]
info["type"] = info.building_id.map(tgroup)
N = 150
cells = info.groupby(["site", "type"]).size().rename("n").reset_index()
cells["exact"] = cells.n * N / cells.n.sum()
cells["take"] = np.floor(cells.exact).astype(int)
extra = N - cells["take"].sum()
cells.loc[(cells.exact - cells["take"]).sort_values(ascending=False).index[:extra], "take"] += 1
cells["take"] = np.minimum(cells["take"], cells.n)
sel = pd.concat([info[(info.site == r.site) & (info.type == r.type)].sample(int(r.take), random_state=SEED)
                 for r in cells.itertuples()]).reset_index(drop=True)
log(len(sel), sel.site.value_counts().to_dict(), sel.type.value_counts().to_dict())

# %%
# 3. Fill short gaps (<= 3 hours) by linear interpolation
def fill_short(s, maxgap=3):
    na = s.isna()
    gap = na.groupby((~na).cumsum()).transform("sum")
    return s.interpolate(limit_area="inside").where(~na | (gap <= maxgap))

E = elec[sel.building_id].apply(fill_short)

# %%
# 4. Weather: temperature, relative humidity from dew point (Magnus), 24-hour mean temperature
wx = pd.read_csv(f"{DATA}/weather.csv", parse_dates=["timestamp"])
wx = wx[wx.site_id.isin(SITES)].drop_duplicates(["site_id", "timestamp"])

def prep(g):
    g = g.set_index("timestamp").sort_index()[["airTemperature", "dewTemperature"]].resample("h").mean()
    g = g.interpolate(limit=6, limit_area="inside").ffill().bfill()
    T, Td = g.airTemperature, g.dewTemperature
    g["temp"] = T
    g["humidity"] = 100 * np.exp(17.625 * Td / (243.04 + Td)) / np.exp(17.625 * T / (243.04 + T))
    g["temp24"] = T.rolling(24, min_periods=12).mean().bfill()
    return g[["temp", "humidity", "temp24"]]

W = pd.concat({s: prep(g) for s, g in wx.groupby("site_id")}, names=["site", "timestamp"]).reset_index()

# Time-alignment check: hour of the day at which temperature peaks on average (local afternoon ~13-16h)
peak = W.assign(h=W.timestamp.dt.hour).groupby(["site", "h"]).temp.mean().groupby(level=0).idxmax()
peak_hours = {s: int(h) for s, (_, h) in peak.items()}
log("hour of mean daily temperature peak by site:", peak_hours)

# %%
# 5. Long table, calendar features, 2016/2017 split
hol = holidays.US(years=[2016, 2017])
L = E.reset_index().melt(id_vars="timestamp", var_name="building_id", value_name="load")
L = L.merge(sel, on="building_id").merge(W, on=["site", "timestamp"], how="left")
L["year"] = L.timestamp.dt.year
L["month"] = L.timestamp.dt.month
L["hour"] = L.timestamp.dt.hour
L["dow"] = L.timestamp.dt.dayofweek
L["how"] = L.dow * 24 + L.hour
L["holiday"] = L.timestamp.dt.date.map(lambda d: d in hol).astype(int)
mean16 = L[L.year == 2016].groupby("building_id")["load"].mean().rename("mean16")
L = L.merge(mean16, on="building_id")
L["y_norm"] = L["load"] / L.mean16
L = L.sort_values(["building_id", "timestamp"]).reset_index(drop=True)
yoy = L[L.year == 2017].groupby("building_id")["load"].mean() / mean16 - 1
FLAGGED = sorted(yoy.index[yoy.abs() > .5])
log("median |YoY|:", round(yoy.abs().median(), 4), " share >10%:", round((yoy.abs() > .10).mean(), 3),
    " >50%:", len(FLAGGED), FLAGGED)
tr, te = L[L.year == 2016].copy(), L[L.year == 2017].copy()

# %%
# 6. Models: TOWT (one per building) and LightGBM (one global model)
KN = [40, 55, 65, 80, 90]

def temp_basis(Tf):
    b = [np.minimum(Tf, KN[0])]
    for lo, hi in zip(KN[:-1], KN[1:]):
        b.append(np.clip(Tf, lo, hi) - lo)
    b.append(np.maximum(Tf - KN[-1], 0))
    return np.column_stack(b)                       # 6 segments

def towt(trb, teb):
    trb = trb.dropna(subset=["load", "temp"])
    Ttr = trb.temp.values * 9 / 5 + 32
    resid = trb["load"].values - np.polyval(np.polyfit(Ttr, trb["load"].values, 1), Ttr)
    occ_how = pd.Series(resid > 0).groupby(trb.how.values).mean().reindex(range(168), fill_value=0) > .65
    def design(d):
        Tf = d.temp.values * 9 / 5 + 32
        occ = occ_how.values[d.how.values].astype(float)[:, None]
        return np.hstack([np.eye(168)[d.how.values], occ * temp_basis(Tf), (1 - occ) * Tf[:, None]])
    coef, *_ = np.linalg.lstsq(design(trb), trb["load"].values, rcond=None)
    return design(teb) @ coef

def towt_all(train, test):
    out = pd.Series(np.nan, index=test.index)
    for b, g in test.groupby("building_id", observed=True):
        out.loc[g.index] = towt(train[train.building_id == b], g)
    return out

CAT = ["building_id", "site", "type"]
F = ["hour", "dow", "holiday", "temp", "humidity", "temp24"] + CAT
for c in CAT:
    cs = pd.CategoricalDtype(sorted(L[c].unique()))
    tr[c] = tr[c].astype(cs)
    te[c] = te[c].astype(cs)

def lgbm_fit_predict(train, test):
    t = train.dropna(subset=["y_norm"])
    m = lgb.LGBMRegressor(**LGB_PARAMS).fit(t[F], t.y_norm)
    return m.predict(test[F]) * test.mean16.values

te["towt"] = towt_all(tr, te)
log("TOWT done")
te["lgbm"] = lgbm_fit_predict(tr, te)
log("LightGBM done")
te[["building_id", "timestamp", "load", "towt", "lgbm"]].to_csv(f"{OUT}/predictions_2017.csv", index=False)
sel.assign(flagged_over_50pct=sel.building_id.isin(FLAGGED), yoy_change=sel.building_id.map(yoy).round(4)) \
   .to_csv(f"{OUT}/selected_buildings.csv", index=False)

# %%
# 7. Forecast accuracy on 2017
MODELS = [("towt", "TOWT"), ("lgbm", "LightGBM")]

def acc(g, col):
    d = g.dropna(subset=["load", col]); e = d[col] - d["load"]
    return pd.Series({"MAE": e.abs().mean(), "RMSE": np.sqrt((e**2).mean()),
                      "CV": np.sqrt((e**2).mean()) / d["load"].mean() * 100,
                      "NMBE": e.sum() / d["load"].sum() * 100})

rows, by_b = [], []
for col, name in MODELS:
    a = te.groupby("building_id", observed=True).apply(lambda g: acc(g, col))
    a["pass_G14"] = (a.CV <= 30) & (a.NMBE.abs() <= 10)
    by_b.append(a.assign(model=name))
    rows.append({"model": name, **a[["MAE", "RMSE", "CV", "NMBE"]].median().round(2).to_dict(),
                 "pass_G14_pct": round(100 * a.pass_G14.mean(), 1)})
pd.concat(by_b).to_csv(f"{OUT}/accuracy_by_building.csv")
ACC = pd.DataFrame(rows); ACC.to_csv(f"{OUT}/table3_accuracy.csv", index=False)
log("\n" + ACC.to_string(index=False))

# %%
# 8. Simulated savings: estimated yearly saving S_b(s) for each building and saving level
def S_matrix(df, col, cut=None):
    """cut: optional function (group, s) -> hourly kWh removed; default is a uniform cut s*y."""
    out = {}
    for b, g in df.groupby("building_id", observed=True):
        d = g.dropna(subset=["load", col]); yh, y = d[col].values, d["load"].values
        out[b] = [(yh - (y - (s * y if cut is None else cut(d, s)))).sum() / yh.sum() for s in SAV]
    return pd.DataFrame(out, index=SAV).T            # rows = buildings, columns = s

S = {name: S_matrix(te, col) for col, name in MODELS}
for name in S:
    S[name].to_csv(f"{OUT}/savings_estimates_{name}.csv")

# %%
# 9. Conformal margin helpers
def k_rank(n, alpha=ALPHA):
    """Rank (1-based) of the order statistic used as the margin: ceil((n+1)(1-alpha))."""
    return math.ceil((n + 1) * (1 - alpha))

def margin(cal_scores, alpha=ALPHA, finite=True):
    x = np.sort(np.asarray(cal_scores)); n = len(x)
    if not finite:
        return np.quantile(x, 1 - alpha)
    k = k_rank(n, alpha)
    return np.inf if k > n else x[k - 1]

def mrds(D, fs=None):
    fs = D[0] if fs is None else fs
    if fs > ALPHA:
        return np.nan                    # undefined
    ok = [s for s, d in zip(SAV, D) if s > 0 and d >= DETECT]
    return min(ok) if ok else np.inf

log("order statistics: half-split n=75 ->", k_rank(75), "; leave-one-out n=149 ->", k_rank(149))

# %%
# 10. Half-split conformal margin (200 random splits), finite-sample and plain quantile
rng = np.random.default_rng(SEED)
PERMS = [rng.permutation(150) for _ in range(N_SPLIT)]   # same splits for both models

def half_split(Sm, finite=True):
    X = Sm.values; nb = len(X)
    det, cnt, mg = np.zeros(len(SAV)), 0, []
    perms = PERMS if nb == 150 else [np.random.default_rng(SEED + i).permutation(nb) for i in range(N_SPLIT)]
    for p in perms:
        cal, tst = p[: nb // 2], p[nb // 2:]
        m = margin(X[cal, 0], finite=finite); mg.append(m)
        det += (X[tst] > m).sum(axis=0); cnt += len(tst)
    D = det / cnt
    return D, float(np.mean(mg))

HS = []
for subset, ids in [("all", None), ("excl_flagged", FLAGGED)]:
    for name in S:
        Sm = S[name] if ids is None else S[name].drop(index=ids)
        for finite in (True, False):
            D, mg = half_split(Sm, finite)
            HS.append({"subset": subset, "model": name, "finite_sample": finite, "n_buildings": len(Sm),
                       "margin_pct": round(100 * mg, 2), "MRDS_pct": 100 * mrds(D),
                       **{f"D_{100*s:g}": round(100 * d, 1) for s, d in zip(SAV, D)}})
HS = pd.DataFrame(HS); HS.to_csv(f"{OUT}/halfsplit_detection.csv", index=False)
log("\n" + HS.to_string(index=False))

# %%
# 11. Leave-one-out margins and building bootstrap
#   (a) conditional: LOO decisions fixed, buildings resampled -> uncertainty from building sampling only
#   (b) recalibrated: in each resample the LOO margins are recomputed from the resampled buildings
#       (all copies of the judged building are left out of its own calibration set)
def loo_margins(s0):
    return np.array([margin(np.delete(s0, i)) for i in range(len(s0))])

def loo_bootstrap(Sm, n_boot=N_BOOT, seed=SEED):
    X = Sm.values; nb = len(X); s0 = X[:, 0]
    m = loo_margins(s0); det = X > m[:, None]
    point = det.mean(axis=0)
    r = np.random.default_rng(seed)
    idx = r.integers(0, nb, size=(n_boot, nb))
    cond = det[idx].mean(axis=1)                          # (a)
    recal = np.empty((n_boot, len(SAV)))                  # (b)
    for t in range(n_boot):
        ii = idx[t]; vals = s0[ii]; mm = np.empty(nb)
        for u in np.unique(ii):
            mm[ii == u] = margin(vals[ii != u])
        recal[t] = (X[ii] > mm[:, None]).mean(axis=0)
    return point, m, cond, recal

def summarize_boot(B):
    lo, hi = np.quantile(B, [.05, .95], axis=0)
    dist = pd.Series([mrds(b) for b in B]).map(lambda v: "undefined" if np.isnan(v) else
                                               (">30" if np.isinf(v) else f"{100*v:g}"))
    return lo, hi, dist.value_counts(normalize=True).mul(100).round(1).to_dict(), float((B[:, 0] > ALPHA).mean())

LOO_ROWS, MRDS_ROWS, LOO = [], [], {}
for subset, ids in [("all", None), ("excl_flagged", FLAGGED)]:
    for name in S:
        Sm = S[name] if ids is None else S[name].drop(index=ids)
        point, m, cond, recal = loo_bootstrap(Sm)
        LOO[(subset, name)] = (Sm.index, m, point)
        for kind, B in (("conditional", cond), ("recalibrated", recal)):
            lo, hi, dist, p_fs = summarize_boot(B)
            for s, p, l, h in zip(SAV, point, lo, hi):
                LOO_ROWS.append({"subset": subset, "model": name, "bootstrap": kind, "saving_pct": 100 * s,
                                 "D_pct": round(100 * p, 1), "ci05": round(100 * l, 1), "ci95": round(100 * h, 1)})
            MRDS_ROWS.append({"subset": subset, "model": name, "bootstrap": kind, "n_buildings": len(Sm),
                              "median_margin_pct": round(100 * np.median(m), 2),
                              "point_MRDS_pct": 100 * mrds(point), "share_FS_over_10pct": round(100 * p_fs, 1),
                              "MRDS_distribution_pct": json.dumps(dist)})
        log("LOO done:", subset, name)
pd.DataFrame(LOO_ROWS).to_csv(f"{OUT}/loo_detection_ci.csv", index=False)
MR = pd.DataFrame(MRDS_ROWS); MR.to_csv(f"{OUT}/loo_mrds_bootstrap.csv", index=False)
log("\n" + MR.to_string(index=False))

# %%
# 12. Within-year margin (the industry-style approach): out-of-sample 2016 errors only
#   2016 is split into six 2-month blocks; each block is predicted by models fitted on the other ten months
#   (LightGBM's per-building scaling mean is also taken from those ten months only).
#   For each building, 52 weekly error sums are resampled 2,000 times to give the distribution of a yearly
#   no-saving estimate; its 90th percentile is that building's own margin.
tr["block"] = (tr.month - 1) // 2
cv = []
for k in range(6):
    fit, hold = tr[tr.block != k].copy(), tr[tr.block == k].copy()
    # LightGBM's scaling mean comes from the ten training months only, so nothing from the held-out block leaks in
    mfit = fit.groupby("building_id", observed=True)["load"].mean()
    fit["mean16"] = fit["building_id"].astype(str).map(mfit.rename(index=str)).astype(float).values
    hold["mean16"] = hold["building_id"].astype(str).map(mfit.rename(index=str)).astype(float).values
    fit["y_norm"] = fit["load"] / fit["mean16"]
    hold["towt"] = towt_all(fit, hold)
    hold["lgbm"] = lgbm_fit_predict(fit, hold)
    cv.append(hold[["building_id", "timestamp", "load", "towt", "lgbm"]])
    log("within-year CV block", k + 1, "of 6")
cv = pd.concat(cv).sort_values(["building_id", "timestamp"])
cv.to_csv(f"{OUT}/cv_predictions_2016.csv", index=False)

def within_year_margins(col, n_boot=N_BOOT, seed=SEED):
    r = np.random.default_rng(seed); out = {}
    for b, g in cv.groupby("building_id", observed=True):
        d = g.dropna(subset=["load", col])
        wk = d.timestamp.dt.isocalendar().week.values
        w = pd.DataFrame({"err": d[col].values - d["load"].values, "pred": d[col].values, "wk": wk}) \
              .groupby("wk").sum()
        pick = r.integers(0, len(w), size=(n_boot, 52))
        yearly = w.err.values[pick].sum(axis=1) / w.pred.values[pick].sum(axis=1)
        out[b] = np.quantile(yearly, 1 - ALPHA)
    return pd.Series(out)

COMP = []
for col, name in MODELS:
    wm = within_year_margins(col).reindex(S[name].index)
    det = S[name].values > wm.values[:, None]
    D = det.mean(axis=0)
    COMP.append({"method": "Within-year (2016 errors, per building)", "model": name,
                 "margin_pct": round(100 * wm.median(), 2), "FS_pct": round(100 * D[0], 1),
                 "D20_pct": round(100 * D[SAV.index(.20)], 1), "MRDS_pct": 100 * mrds(D)})
    for subset, label in [("all", "Cross-building half-split")]:
        h = HS[(HS.subset == subset) & (HS.model == name) & HS.finite_sample].iloc[0]
        COMP.append({"method": label, "model": name, "margin_pct": h.margin_pct, "FS_pct": h.D_0,
                     "D20_pct": h.D_20, "MRDS_pct": h.MRDS_pct})
    _, m, point = LOO[("all", name)]
    COMP.append({"method": "Cross-building leave-one-out", "model": name, "margin_pct": round(100 * np.median(m), 2),
                 "FS_pct": round(100 * point[0], 1), "D20_pct": round(100 * point[SAV.index(.20)], 1),
                 "MRDS_pct": 100 * mrds(point)})
COMP = pd.DataFrame(COMP); COMP.to_csv(f"{OUT}/method_comparison.csv", index=False)
log("\n" + COMP.to_string(index=False))

# %%
# 13. Site dependence
#   (a) by site: leave-one-out decisions (margins from all other buildings) summarised per site,
#       with a 90% bootstrap interval from resampling buildings within the site
#   (b) leave-one-site-out: margin from the other two sites, applied to the held-out site
SITE_OF = sel.set_index("building_id").site
SITE_ROWS, LOSO_ROWS = [], []
r = np.random.default_rng(SEED)
for name in S:
    ids, m, _ = LOO[("all", name)]
    X = S[name].loc[ids].values; det = X > m[:, None]
    sites = SITE_OF.reindex(ids).values
    for site in SITES:
        dd = det[sites == site]; n = len(dd)
        B = dd[r.integers(0, n, size=(N_BOOT, n))].mean(axis=1)
        lo, hi = np.quantile(B, [.05, .95], axis=0)
        for s in (0, .15, .20, .25):
            j = SAV.index(s)
            SITE_ROWS.append({"model": name, "site": site, "n": n, "saving_pct": 100 * s,
                              "D_pct": round(100 * dd[:, j].mean(), 1),
                              "ci05": round(100 * lo[j], 1), "ci95": round(100 * hi[j], 1)})
    Sall = S[name]
    for site in SITES:
        held = Sall[SITE_OF.reindex(Sall.index).values == site]
        cal = Sall[SITE_OF.reindex(Sall.index).values != site]
        mg = margin(cal[0].values)
        D = (held.values > mg).mean(axis=0)
        LOSO_ROWS.append({"model": name, "held_out_site": site, "n_cal": len(cal), "k_rank": k_rank(len(cal)),
                          "n_test": len(held), "margin_pct": round(100 * mg, 2), "MRDS_pct": 100 * mrds(D),
                          **{f"D_{100*s:g}": round(100 * d, 1) for s, d in zip(SAV, D)}})
SITE_T = pd.DataFrame(SITE_ROWS); SITE_T.to_csv(f"{OUT}/site_results_loo.csv", index=False)
LOSO = pd.DataFrame(LOSO_ROWS); LOSO.to_csv(f"{OUT}/leave_one_site_out.csv", index=False)
log("\n" + SITE_T.to_string(index=False)); log("\n" + LOSO.to_string(index=False))

# %%
# 14. Upgrade-shaped savings with the same yearly kWh as the uniform cut
#   occupied: the saving is taken only from weekday, non-holiday hours 08:00-17:59, in proportion to load
#   hvac:     the saving is spread in proportion to load x |temperature - 18 C| (heating and cooling need)
#   Each shape is scaled so its yearly kWh saved equals s x yearly kWh, the same as the uniform cut.
#   Because S_b(s) only uses yearly sums, the decision should not change; any difference comes only from
#   hours where the shaped cut would exceed the load and is capped.
def shaped(weight_fn):
    def cut(d, s):
        y = d["load"].values
        w = np.nan_to_num(weight_fn(d) * y)
        if w.sum() == 0:
            return s * y
        return np.minimum(s * y.sum() * w / w.sum(), y)   # never cut below zero load
    return cut

occupied = shaped(lambda d: ((d.dow < 5) & (d.holiday == 0) & d.hour.between(8, 17)).astype(float).values)
hvac = shaped(lambda d: np.abs(d.temp.values - 18.0))
SH = []
for col, name in MODELS:
    ids, m, point = LOO[("all", name)]
    base = S[name].loc[ids].values
    for shape, fn in (("uniform", None), ("occupied hours", occupied), ("HVAC-weighted", hvac)):
        Sm = S_matrix(te, col, fn).loc[ids].values
        D = (Sm > m[:, None]).mean(axis=0)
        SH.append({"model": name, "shape": shape, "MRDS_pct": 100 * mrds(D),
                   "decisions_changed": int(((Sm > m[:, None]) != (base > m[:, None])).sum()),
                   "max_abs_diff_in_S_pctpt": round(100 * np.abs(Sm - base).max(), 6),
                   **{f"D_{100*s:g}": round(100 * d, 1) for s, d in zip(SAV, D)}})
SH = pd.DataFrame(SH); SH.to_csv(f"{OUT}/upgrade_shapes.csv", index=False)
log("\n" + SH.to_string(index=False))

# Shortfall from capping: realized yearly saving of each shape versus the target s, per saving level
RS = []
for shape, fn in (("occupied hours", occupied), ("HVAC-weighted", hvac)):
    for b, g in te.groupby("building_id", observed=True):
        d = g.dropna(subset=["load"])
        for s in SAV:
            short = 100 * (s - fn(d, s).sum() / d["load"].sum())
            RS.append({"shape": shape, "building_id": b, "s_pct": 100 * s, "shortfall_pctpt": short})
RS = pd.DataFrame(RS)
RS = (RS.groupby(["shape", "s_pct"]).shortfall_pctpt
        .agg(buildings_capped=lambda x: int((x > 0.01).sum()), mean_shortfall_pctpt="mean",
             max_shortfall_pctpt="max").round(3).reset_index())
RS.to_csv(f"{OUT}/upgrade_shape_shortfall.csv", index=False)
log("\n" + RS.to_string(index=False))

# %%
# 15. Figures
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
plt.rcParams.update({"font.family": "serif", "font.size": 8})
BLUE, ORANGE, INK, GRID = "#257de0", "#f47230", "#1f1f1f", "#e4e4e4"

# Fig. 1: median-accuracy office building, 6-12 March 2017
acc_t = pd.read_csv(f"{OUT}/accuracy_by_building.csv")
offices = acc_t[(acc_t.model == "TOWT") & acc_t.building_id.str.contains("_office_")].sort_values("CV")
fig1_b = offices.iloc[len(offices) // 2].building_id
w = te[(te.building_id == fig1_b) & (te.timestamp >= "2017-03-06") & (te.timestamp < "2017-03-13")]
fig, ax = plt.subplots(figsize=(3.5, 2.0), dpi=300)
ax.plot(w.timestamp, w["load"], color=BLUE, lw=1.1, label="Actual")
ax.plot(w.timestamp, w.towt, color=ORANGE, lw=1.1, ls="--", label="TOWT prediction")
ax.set_ylabel("Electricity (kWh)"); ax.set_xlabel("March 2017", fontsize=7)
ax.xaxis.set_major_locator(mdates.DayLocator()); ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d"))
ax.tick_params(labelsize=7, colors="#6b6b6b"); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="upper right", ncol=2)
fig.tight_layout(pad=.3); fig.savefig(f"{OUT}/figures/fig1_week_office.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)
log("Fig. 1 building:", fig1_b)

# Fig. 2: detection curves, leave-one-out margin, 90% bootstrap bands with margins re-estimated in each resample
T = pd.read_csv(f"{OUT}/loo_detection_ci.csv")
T = T[(T.subset == "all") & (T.bootstrap == "recalibrated")]
fig, ax = plt.subplots(figsize=(3.5, 2.45), dpi=300)
for name, c, mk in (("TOWT", BLUE, "o"), ("LightGBM", ORANGE, "s")):
    t = T[T.model == name]
    ax.fill_between(t.saving_pct, t.ci05, t.ci95, color=c, alpha=.15, lw=0)
    ax.plot(t.saving_pct, t.D_pct, color=c, lw=1.4, marker=mk, ms=3.5, label=name, mec="white", mew=.5)
ax.axhline(80, color=INK, lw=.8, ls="--"); ax.axhline(10, color=INK, lw=.8, ls=":")
ax.text(.3, 82, "80% detection target", fontsize=7); ax.text(30, 12.5, "10% false-savings limit", fontsize=7, ha="right")
ax.set_xlabel("Injected saving (%)"); ax.set_ylabel("Detection rate D(s) (%)")
ax.set_xlim(-.5, 30.8); ax.set_ylim(0, 102); ax.grid(axis="y", color=GRID, lw=.6); ax.set_axisbelow(True)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.legend(loc="center right", bbox_to_anchor=(1, .42), frameon=False, fontsize=7)
fig.tight_layout(pad=.3); fig.savefig(f"{OUT}/figures/fig2_detection_curve.png", bbox_inches="tight", pad_inches=.03); plt.close(fig)

json.dump({"passed_quality": len(keep), "candidates": int(elec.shape[1]), "flagged": FLAGGED,
           "median_abs_yoy": float(yoy.abs().median()), "share_yoy_over_10pct": float((yoy.abs() > .1).mean()),
           "temperature_peak_hour": peak_hours, "fig1_building": fig1_b,
           "k_rank_half_split": k_rank(75), "k_rank_loo": k_rank(149)},
          open(f"{OUT}/run_summary.json", "w"), indent=2)
log("finished")
