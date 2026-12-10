"""Two follow-up checks.

1. Within the same city and calendar month, does a model rank flood days above other days?
   This removes everything that place and season already explain.
2. How did the models and the climatological baseline compare in 2022, the year of the
   largest floods in the record?
"""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("models", ROOT / "Code" / "05_models.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)

NAMES = ["Climatology", "Three-day rainfall", "Logistic regression", "Random forest", "XGBoost"]
RIVER_CITIES = ["Lokoja", "Makurdi", "Asaba", "Yenagoa", "Yola"]


def strata_counts(frame, score):
    """Concordant pairs and total pairs inside every city-month that has a flood."""
    rows = []
    for key, g in frame.groupby(["city", "month"]):
        pos = g.loc[g["flood"] == 1, score].to_numpy()
        neg = np.sort(g.loc[g["flood"] == 0, score].to_numpy())
        if len(pos) == 0 or len(neg) == 0:
            continue
        below = np.searchsorted(neg, pos, side="left")
        ties = np.searchsorted(neg, pos, side="right") - below
        rows.append((key[0], key[1], below.sum() + 0.5 * ties.sum(), len(pos) * len(neg)))
    return pd.DataFrame(rows, columns=["city", "month", "wins", "pairs"])


def within_auc(counts):
    return counts["wins"].sum() / counts["pairs"].sum()


def main():
    results = json.loads((M.RES / "results.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(M.RES / "test_predictions.csv", parse_dates=["date"])
    t = M.load(lead=1)
    extra = t.loc[t["year"].isin(M.TEST_YEARS), ["date", "city", "rain_1d", "river_percentile", "soil_top"]]
    pred = pred.merge(extra, on=["date", "city"], validate="one_to_one")

    # strata are city-month cells; cells are resampled to give the interval
    rng = np.random.default_rng(M.SEED)
    labels = {n: n for n in NAMES[1:]}
    labels.update({"rain_1d": "Previous day's rainfall", "river_percentile": "River discharge percentile",
                   "soil_top": "Surface soil moisture"})
    out = {}
    for column, label in labels.items():
        c = strata_counts(pred, column)
        wins, pairs = c["wins"].to_numpy(), c["pairs"].to_numpy()
        boot = []
        for _ in range(2000):
            i = rng.integers(0, len(c), len(c))
            boot.append(wins[i].sum() / pairs[i].sum())
        out[label] = {"auc": float(within_auc(c)), "ci": [float(np.percentile(boot, 2.5)),
                                                          float(np.percentile(boot, 97.5))],
                      "strata": int(len(c))}
        print(label, round(out[label]["auc"], 3), [round(v, 3) for v in out[label]["ci"]])
    results["within_city_month"] = out

    # 2022, models trained on 2016-2021
    clim = M.climatology(t, M.TRAIN_YEARS)
    year = t["year"].isin(M.VALID_YEARS).to_numpy()
    y = t.loc[year, "flood"].to_numpy()
    wet = {"Climatology": {"roc_auc": float(roc_auc_score(y, clim[year])),
                           "average_precision": float(average_precision_score(y, clim[year]))}}
    d, X = M.prepare(t, M.TRAIN_YEARS, M.FEATURES)
    tr, va = d["year"].isin(M.TRAIN_YEARS), d["year"].isin(M.VALID_YEARS)
    for name in M.GRIDS:
        predict, _ = M.fit_model(name, results["tuning"][name]["settings"], X[tr], d.loc[tr, "flood"])
        p = predict(X[va])
        wet[name] = {"roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p))}
        if name == results["chosen_model"]:
            v = d.loc[va, ["date", "city", "month", "flood"]].copy()
            v["p"] = p
            wet["within_city_month_chosen"] = float(within_auc(strata_counts(v, "p")))
            river = v["city"].isin(RIVER_CITIES)
            wet["river_cities"] = {"flood_days": int(v.loc[river, "flood"].sum()),
                                   "average_precision": float(average_precision_score(v.loc[river, "flood"], v.loc[river, "p"])),
                                   "climatology_average_precision": float(average_precision_score(
                                       v.loc[river, "flood"], clim[year][river.to_numpy()]))}
    wet["flood_days"] = int(y.sum())
    results["year_2022"] = wet
    print(json.dumps(wet, indent=1))

    # river cities in the test years
    river = pred["city"].isin(RIVER_CITIES)
    chosen = results["chosen_model"]
    results["river_cities_test"] = {
        "cities": RIVER_CITIES, "flood_days": int(pred.loc[river, "flood"].sum()),
        "roc_auc": float(roc_auc_score(pred.loc[river, "flood"], pred.loc[river, chosen])),
        "climatology_roc_auc": float(roc_auc_score(pred.loc[river, "flood"], pred.loc[river, "Climatology"])),
        "average_precision": float(average_precision_score(pred.loc[river, "flood"], pred.loc[river, chosen])),
        "climatology_average_precision": float(average_precision_score(pred.loc[river, "flood"], pred.loc[river, "Climatology"]))}
    print(results["river_cities_test"])
    (M.RES / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
