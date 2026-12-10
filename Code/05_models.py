"""Train and test the flood models.

Training uses 2016-2021, settings are chosen on 2022, and 2023-2025 is used once for testing.
Every statistic that depends on flood records is computed from training years only.
"""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
RES = ROOT / "Results"
SEED = 42

TRAIN_YEARS = list(range(2016, 2022))
VALID_YEARS = [2022]
TEST_YEARS = [2023, 2024, 2025]

CONTEXT = ["season_sin", "season_cos", "lat", "city_rate"]
RAIN = ["rain_1d", "rain_3d", "rain_7d", "rain_14d", "rain_30d", "rain_max_7d",
        "rain_hours_3d", "rain_index", "rain_3d_local", "rain_30d_local"]
LAND = ["soil_top", "soil_deep", "humidity_3d", "temperature_3d", "evaporation_7d"]
RIVER = ["river_log", "river_vs_normal", "river_percentile", "river_change_7d"]
DYNAMIC = RAIN + LAND + RIVER
FEATURES = CONTEXT + DYNAMIC

GRIDS = {
    "Logistic regression": [{"C": c} for c in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)],
    "Random forest": [dict(max_depth=d, min_samples_leaf=l) for d, l in
                      itertools.product((6, 10, 16), (10, 30, 100))],
    "XGBoost": [dict(max_depth=d, learning_rate=r, n_estimators=n, min_child_weight=w)
                for d, r, n, w in itertools.product((2, 3, 4), (0.01, 0.03), (300, 600), (5, 20))],
}


def load(lead, radius=25):
    """Predict a flood on day t from conditions observed up to day t - lead."""
    t = pd.read_pickle(DATA / "city_days_all_dates.pkl").sort_values(["city", "date"])
    t[DYNAMIC] = t.groupby("city")[DYNAMIC].shift(lead)
    t = t[t["date"].between("2016-01-01", "2025-12-31")].copy()
    t["flood"] = t[f"flood_{radius}km"]
    t["year"] = t["date"].dt.year
    t["month"] = t["date"].dt.month
    angle = 2 * np.pi * t["date"].dt.dayofyear / 365.25
    t["season_sin"], t["season_cos"] = np.sin(angle), np.cos(angle)
    return t.reset_index(drop=True)


def city_rate(t, fit_years):
    """Share of flood days in each city. A training year never counts its own floods."""
    fit = t[t["year"].isin(fit_years)]
    overall = fit["flood"].mean()
    k = 365
    totals = fit.groupby("city")["flood"].agg(["sum", "count"])
    by_year = fit.groupby(["city", "year"])["flood"].agg(["sum", "count"])
    rate = (t["city"].map((totals["sum"] + k * overall) / (totals["count"] + k))).to_numpy().copy()
    for year in fit_years:
        mask = (t["year"] == year).to_numpy()
        own = by_year.xs(year, level="year")
        s = totals["sum"] - own["sum"]
        n = totals["count"] - own["count"]
        rate[mask] = t.loc[mask, "city"].map((s + k * overall) / (n + k)).to_numpy()
    return rate


def climatology(t, fit_years):
    """Baseline: how often this city has flooded in this month in earlier years."""
    fit = t[t["year"].isin(fit_years)]
    overall = fit["flood"].mean()
    city = fit.groupby("city")["flood"].mean()
    month = fit.groupby("month")["flood"].mean()
    cm = fit.groupby(["city", "month"])["flood"].agg(["sum", "count"])
    k = 90
    keys = pd.MultiIndex.from_frame(t[["city", "month"]])
    prior = t["city"].map(city).to_numpy() * t["month"].map(month).to_numpy() / overall
    s = cm["sum"].reindex(keys).fillna(0).to_numpy()
    n = cm["count"].reindex(keys).fillna(0).to_numpy()
    return (s + k * prior) / (n + k)


def fit_model(name, params, X, y):
    if name == "Logistic regression":
        scaler = StandardScaler().fit(X)
        m = LogisticRegression(max_iter=5000, **params).fit(scaler.transform(X), y)
        return (lambda Z: m.predict_proba(scaler.transform(Z))[:, 1]), (m, scaler)
    if name == "Random forest":
        m = RandomForestClassifier(n_estimators=500, max_features="sqrt", n_jobs=-1,
                                   random_state=SEED, **params).fit(X, y)
    else:
        m = XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0, n_jobs=8,
                          random_state=SEED, eval_metric="logloss", **params).fit(X, y)
    return (lambda Z: m.predict_proba(Z)[:, 1]), (m, None)


def prepare(t, fit_years, features):
    t = t.copy()
    t["city_rate"] = city_rate(t, fit_years)
    return t, t[features].fillna(t.loc[t["year"].isin(fit_years), features].median())


def tune(t, name, features=FEATURES):
    d, X = prepare(t, TRAIN_YEARS, features)
    tr, va = d["year"].isin(TRAIN_YEARS), d["year"].isin(VALID_YEARS)
    scores = []
    for params in GRIDS[name]:
        predict, _ = fit_model(name, params, X[tr], d.loc[tr, "flood"])
        scores.append((average_precision_score(d.loc[va, "flood"], predict(X[va])), params))
    return max(scores, key=lambda s: s[0])


def final_fit(t, name, params, features=FEATURES):
    fit_years = TRAIN_YEARS + VALID_YEARS
    d, X = prepare(t, fit_years, features)
    tr, te = d["year"].isin(fit_years), d["year"].isin(TEST_YEARS)
    predict, parts = fit_model(name, params, X[tr], d.loc[tr, "flood"])
    return d[te], X[te], predict(X[te]), predict, parts


def alert_scores(y, p, share):
    """Warn on the given share of city-days with the highest risk."""
    n = int(round(share * len(y)))
    top = np.argsort(-p, kind="stable")[:n]
    hits = y[top].sum()
    return {"recall": float(hits / y.sum()), "precision": float(hits / n)}


def metrics(y, p):
    return {"roc_auc": float(roc_auc_score(y, p)),
            "average_precision": float(average_precision_score(y, p)),
            "lift": float(average_precision_score(y, p) / y.mean()),
            "alert_5": alert_scores(y, p, 0.05),
            "alert_10": alert_scores(y, p, 0.10)}


def bootstrap(y, preds, weeks, reps=1000):
    """Resample whole weeks so that floods in the same storm stay together."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(weeks == w) for w in np.unique(weeks)]
    out = {name: {"roc_auc": [], "average_precision": []} for name in preds}
    for _ in range(reps):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if y[idx].sum() == 0:
            continue
        for name, p in preds.items():
            out[name]["roc_auc"].append(roc_auc_score(y[idx], p[idx]))
            out[name]["average_precision"].append(average_precision_score(y[idx], p[idx]))
    return {n: {k: np.array(v) for k, v in d.items()} for n, d in out.items()}


def ci(values):
    return [float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))]


def main():
    RES.mkdir(exist_ok=True)
    t = load(lead=1)
    results = {"design": {"lead_days": 1, "radius_km": 25, "train": TRAIN_YEARS,
                          "validation": VALID_YEARS, "test": TEST_YEARS, "features": FEATURES}}
    counts = {}
    for label, years in (("train", TRAIN_YEARS), ("validation", VALID_YEARS), ("test", TEST_YEARS)):
        s = t[t["year"].isin(years)]
        counts[label] = {"city_days": int(len(s)), "flood_days": int(s["flood"].sum()),
                         "share": float(s["flood"].mean())}
    results["counts"] = counts
    print(counts, flush=True)

    best, preds = {}, {}
    for name in GRIDS:
        score, params = tune(t, name)
        best[name] = params
        results.setdefault("tuning", {})[name] = {"validation_average_precision": float(score),
                                                  "settings": params}
        print(name, round(score, 4), params, flush=True)

    fit_years = TRAIN_YEARS + VALID_YEARS
    test_mask = t["year"].isin(TEST_YEARS)
    preds["Climatology"] = climatology(t, fit_years)[test_mask.to_numpy()]
    preds["Three-day rainfall"] = t.loc[test_mask, "rain_3d_local"].fillna(0).to_numpy()
    models = {}
    for name in GRIDS:
        test, X_test, p, predict, parts = final_fit(t, name, best[name])
        preds[name] = p
        models[name] = (test, X_test, predict, parts)

    test = t[test_mask]
    y = test["flood"].to_numpy()
    iso = test["date"].dt.isocalendar()
    weeks = (iso["year"].astype(int) * 100 + iso["week"].astype(int)).to_numpy()
    boot = bootstrap(y, preds, weeks)
    table = {}
    for name, p in preds.items():
        m = metrics(y, p)
        m["roc_auc_ci"] = ci(boot[name]["roc_auc"])
        m["average_precision_ci"] = ci(boot[name]["average_precision"])
        if name != "Three-day rainfall":
            m["brier"] = float(brier_score_loss(y, p))
            m["brier_skill"] = float(1 - m["brier"] / brier_score_loss(y, preds["Climatology"]))
        if name != "Climatology":
            diff = boot[name]["average_precision"] - boot["Climatology"]["average_precision"]
            m["ap_gain_over_climatology_ci"] = ci(diff)
            diff = boot[name]["roc_auc"] - boot["Climatology"]["roc_auc"]
            m["auc_gain_over_climatology_ci"] = ci(diff)
        table[name] = m
    results["test"] = table
    print(json.dumps(table, indent=1), flush=True)

    # model to carry forward: highest validation score
    chosen = max(GRIDS, key=lambda n: results["tuning"][n]["validation_average_precision"])
    results["chosen_model"] = chosen
    out = test[["date", "city", "zone", "year", "month", "flood"]].copy()
    for name, p in preds.items():
        out[name] = p
    out.to_csv(RES / "test_predictions.csv", index=False)

    # what each group of inputs adds
    steps = {"Season and location": CONTEXT, "+ rainfall": CONTEXT + RAIN,
             "+ soil and air": CONTEXT + RAIN + LAND, "+ river discharge": FEATURES}
    ablation = {}
    for label, feats in steps.items():
        _, params = tune(t, chosen, feats)
        te, _, p, _, _ = final_fit(t, chosen, params, feats)
        yy = te["flood"].to_numpy()
        ablation[label] = {"roc_auc": float(roc_auc_score(yy, p)),
                           "average_precision": float(average_precision_score(yy, p))}
        print(label, ablation[label], flush=True)
    results["ablation"] = ablation

    # warning time
    leads = {}
    for lead in (0, 1, 2, 3, 5, 7):
        tl = load(lead=lead)
        row = {}
        for name in GRIDS:
            te, _, p, _, _ = final_fit(tl, name, best[name])
            yy = te["flood"].to_numpy()
            row[name] = {"roc_auc": float(roc_auc_score(yy, p)),
                         "average_precision": float(average_precision_score(yy, p))}
        leads[lead] = row
        print("lead", lead, {n: round(v["average_precision"], 4) for n, v in row.items()}, flush=True)
    results["lead_time"] = leads

    # distance used to attach a flood record to a city
    radius = {}
    for r in (15, 25, 50):
        tr_ = load(lead=1, radius=r)
        te, _, p, _, _ = final_fit(tr_, chosen, best[chosen])
        yy = te["flood"].to_numpy()
        clim = climatology(tr_, fit_years)[tr_["year"].isin(TEST_YEARS).to_numpy()]
        radius[r] = {"flood_days_test": int(yy.sum()),
                     "roc_auc": float(roc_auc_score(yy, p)),
                     "average_precision": float(average_precision_score(yy, p)),
                     "climatology_roc_auc": float(roc_auc_score(yy, clim)),
                     "climatology_average_precision": float(average_precision_score(yy, clim))}
        print("radius", r, radius[r], flush=True)
    results["radius"] = radius

    # what a random split would have reported
    d, X = prepare(t, TRAIN_YEARS + VALID_YEARS + TEST_YEARS, FEATURES)
    X_tr, X_te, y_tr, y_te = train_test_split(X, d["flood"], test_size=0.3, stratify=d["flood"],
                                              random_state=SEED)
    random_split = {}
    for name in GRIDS:
        predict, _ = fit_model(name, best[name], X_tr, y_tr)
        p = predict(X_te)
        random_split[name] = {"roc_auc": float(roc_auc_score(y_te, p)),
                              "average_precision": float(average_precision_score(y_te, p))}
    results["random_split"] = random_split
    print("random split", random_split, flush=True)

    # by zone and by year for the chosen model
    for key in ("zone", "year"):
        rows = {}
        for value, g in out.groupby(key):
            if g["flood"].sum() < 5:
                continue
            rows[str(value)] = {"flood_days": int(g["flood"].sum()), "city_days": int(len(g)),
                                "roc_auc": float(roc_auc_score(g["flood"], g[chosen])),
                                "climatology_roc_auc": float(roc_auc_score(g["flood"], g["Climatology"])),
                                "average_precision": float(average_precision_score(g["flood"], g[chosen])),
                                "climatology_average_precision": float(
                                    average_precision_score(g["flood"], g["Climatology"]))}
        results[f"by_{key}"] = rows

    # importance: loss in average precision when one input is shuffled
    te, X_test, predict, parts = models[chosen]
    yy = te["flood"].to_numpy()
    base = average_precision_score(yy, predict(X_test))
    rng = np.random.default_rng(SEED)
    groups = {"Season": ["season_sin", "season_cos"], "City flood history": ["city_rate"],
              "Latitude": ["lat"], "Rainfall": RAIN, "Soil and air": LAND, "River discharge": RIVER}
    importance = {}
    for label, cols in groups.items():
        drops = []
        for _ in range(20):
            Z = X_test.copy()
            order = rng.permutation(len(Z))
            Z[cols] = Z[cols].to_numpy()[order]
            drops.append(base - average_precision_score(yy, predict(Z)))
        importance[label] = {"mean": float(np.mean(drops)), "sd": float(np.std(drops))}
    results["importance_groups"] = importance

    (RES / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("chosen:", chosen)
    print("saved results.json")


if __name__ == "__main__":
    main()
