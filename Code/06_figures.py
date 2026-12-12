"""Draw every figure in the paper from the saved data and results."""
import importlib.util
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.collections import PatchCollection
from matplotlib.patches import FancyBboxPatch, Patch, Polygon
from sklearn.metrics import precision_recall_curve, roc_curve

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "Data", ROOT / "Results", ROOT / "Figures"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"], "font.size": 9.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7,
    "legend.frameon": False, "savefig.dpi": 300, "savefig.bbox": "tight",
    "xtick.major.width": 0.7, "ytick.major.width": 0.7,
})
BLUE, ORANGE, GREEN, GREY, DARK = "#1f5fa8", "#d1661f", "#2e7d4f", "#8c8c8c", "#222222"
STYLE = {
    "Logistic regression": dict(color=BLUE, ls="-"),
    "Random forest": dict(color=GREEN, ls="-"),
    "XGBoost": dict(color=ORANGE, ls="-"),
    "Climatology": dict(color=DARK, ls="--"),
    "Three-day rainfall": dict(color=GREY, ls=":"),
}


def load_module(name):
    spec = importlib.util.spec_from_file_location(name.replace(".py", ""), ROOT / "Code" / name)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(fig, name):
    fig.savefig(FIG / name)
    plt.close(fig)
    print("saved", name)


def study_map(cities, table):
    extract = load_module("01_extract_floods.py")
    floods = pd.read_csv(DATA / "floods_nigeria_region.csv")
    wanted = set(floods.loc[floods["flood_start_date"].between("2016-01-01", "2025-12-31"), "uuid"])
    shapes = []
    for batch in pq.ParquetFile(extract.SOURCE).iter_batches(batch_size=50_000, columns=["uuid", "geometry"]):
        d = batch.to_pandas()
        for g in d.loc[d["uuid"].isin(wanted), "geometry"]:
            for ring in extract.exterior_rings(bytes(g))[0]:
                shapes.append(Polygon(ring, closed=True))
    days = table.groupby("city")["flood_25km"].sum()
    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    ax.add_collection(PatchCollection(shapes, facecolor="#7fa8cf", edgecolor="#7fa8cf", alpha=0.45, linewidth=0.3))
    sizes = 14 + days.reindex(cities["city"]).to_numpy() * 2.2
    ax.scatter(cities["lon"], cities["lat"], s=sizes, c=ORANGE, edgecolor=DARK, linewidth=0.6, zorder=3)
    offsets = {"Awka": (4, -9), "Asaba": (-14, 10), "Benin City": (-46, -3), "Umuahia": (5, 1), "Owerri": (-10, 7), "Uyo": (4, 2),
               "Calabar": (5, -6), "Port Harcourt": (-8, -14), "Yenagoa": (-40, -2), "Enugu": (5, 2),
               "Abakaliki": (5, -3), "Akure": (-2, -11), "Ado-Ekiti": (3, 4), "Osogbo": (-20, 6),
               "Ibadan": (1, 7), "Abeokuta": (-42, -5), "Ikeja": (-6, -12)}
    for c in cities.itertuples():
        ax.annotate(c.city, (c.lon, c.lat), xytext=offsets.get(c.city, (5, 3)),
                    textcoords="offset points", fontsize=7.2, zorder=4)
    for n in (10, 50, 100):
        ax.scatter([], [], s=14 + n * 2.2, c=ORANGE, edgecolor=DARK, linewidth=0.6, label=f"{n} flood days")
    ax.scatter([], [], marker="s", s=60, c="#7fa8cf", label="Reported flood area")
    ax.legend(loc="lower right", fontsize=8, labelspacing=1.0)
    ax.set_xlim(2.4, 14.9)
    ax.set_ylim(3.9, 14.1)
    ax.set_aspect(1 / np.cos(np.radians(9)))
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    save(fig, "fig01_study_area.png")


def workflow():
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 64)
    ax.axis("off")

    def box(x, y, w, h, text, fill="#ffffff"):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
                                    fc=fill, ec=DARK, lw=0.8))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=8.6, linespacing=1.35)

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))

    box(1, 51, 30, 12, "Flood event records\n(Groundsource)", "#e8eff7")
    box(35, 51, 30, 12, "Meteorological and soil\nmoisture data (ERA5)", "#e8eff7")
    box(69, 51, 30, 12, "River discharge\n(GloFAS)", "#e8eff7")
    box(1, 35, 30, 10, "Events within 25 km\nof 37 cities")
    box(35, 35, 64, 10, "Antecedent predictors computed to the preceding day")
    arrow(16, 51, 16, 45)
    arrow(50, 51, 50, 45)
    arrow(84, 51, 84, 45)
    box(20, 21, 60, 9, "City-day dataset, 2016–2025 (n = 135,161)")
    arrow(16, 35, 36, 30)
    arrow(67, 35, 60, 30)
    box(1, 7, 30, 9, "Training\n2016–2021", "#f6ece3")
    box(35, 7, 30, 9, "Hyperparameter tuning\n2022", "#f6ece3")
    box(69, 7, 30, 9, "Independent test\n2023–2025", "#f6ece3")
    arrow(35, 21, 16, 16)
    arrow(50, 21, 50, 16)
    arrow(65, 21, 84, 16)
    arrow(31, 11.5, 35, 11.5)
    arrow(65, 11.5, 69, 11.5)
    save(fig, "fig02_workflow.png")


def records_per_year(floods_city):
    f = floods_city.drop_duplicates(["city", "flood_start_date"])
    y = f["flood_start_date"].str[:4].astype(int)
    y = y[y.between(2016, 2025)].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6.2, 2.9))
    colours = ["#8fb0d3"] * 6 + ["#c9a27e"] + [BLUE] * 3
    bars = ax.bar(y.index.astype(str), y.values, color=colours, width=0.68)
    ax.bar_label(bars, fontsize=8, padding=2)
    ax.set_ylabel("Flood days (all cities)")
    keys = [Patch(color=colour, label=label) for label, colour in
            (("Training", "#8fb0d3"), ("Validation", "#c9a27e"), ("Test", BLUE))]
    ax.legend(handles=keys, loc="upper left", fontsize=8)
    save(fig, "fig03_floods_per_year.png")


def seasonality(table):
    north = ["North West", "North East", "North Central"]
    fig, axes = plt.subplots(2, 2, figsize=(6.8, 4.4), sharex=True, sharey="row")
    months = np.arange(1, 13)
    for j, (title, mask) in enumerate((("Northern cities", table["zone"].isin(north)),
                                       ("Southern cities", ~table["zone"].isin(north)))):
        s = table[mask]
        floods = s.groupby(s["date"].dt.month)["flood_25km"].sum().reindex(months)
        rain = s.groupby([s["city"], s["date"].dt.year, s["date"].dt.month])["rain_1d"].sum()
        rain = rain.groupby(level=2).mean().reindex(months)
        axes[0, j].bar(months, floods, color=ORANGE, width=0.7)
        axes[1, j].bar(months, rain, color=BLUE, width=0.7)
        axes[0, j].set_title(title, fontsize=10)
        axes[1, j].set_xticks(months, list("JFMAMJJASOND"))
        axes[1, j].set_xlabel("Month")
    axes[0, 0].set_ylabel("Flood days")
    axes[1, 0].set_ylabel("Mean monthly rainfall (mm)")
    fig.tight_layout()
    save(fig, "fig04_seasonality.png")


def around_onset(table):
    t = table.sort_values(["city", "date"]).reset_index(drop=True)
    t["month"] = t["date"].dt.month
    normal = t.groupby(["city", "month"])[["rain_1d", "river_percentile"]].transform("mean")
    offsets = np.arange(-14, 8)
    idx = t.index[(t["flood_25km"] == 1) & t["date"].between("2016-01-15", "2025-12-24")].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.8))
    for ax, col, label, scale in ((axes[0], "rain_1d", "Mean daily rainfall (mm)", 1),
                                  (axes[1], "river_percentile", "River discharge percentile", 100)):
        flood = [t[col].to_numpy()[idx + k].mean() * scale for k in offsets]
        usual = [normal[col].to_numpy()[idx + k].mean() * scale for k in offsets]
        ax.plot(offsets, flood, color=ORANGE, lw=1.6, marker="o", ms=3, label="Flood events")
        ax.plot(offsets, usual, color=DARK, ls="--", lw=1.1, label="Climatological mean")
        ax.axvline(0, color=GREY, lw=0.7)
        ax.set_xlabel("Days relative to flood report")
        ax.set_ylabel(label)
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig05_around_onset.png")


def curves(pred):
    y = pred["flood"]
    fig, ax = plt.subplots(figsize=(4.4, 4.0))
    for name, style in STYLE.items():
        x, h, _ = roc_curve(y, pred[name])
        ax.plot(x, h, lw=1.4, label=name, **style)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.7)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.legend(fontsize=8, loc="lower right")
    ax.set_aspect("equal")
    save(fig, "fig06_roc.png")

    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    top = 0
    for name, style in STYLE.items():
        precision, recall, _ = precision_recall_curve(y, pred[name])
        keep = recall >= 0.02
        top = max(top, precision[keep].max())
        ax.plot(recall[keep], precision[keep], lw=1.4, label=name, **style)
    ax.axhline(y.mean(), color="#bbbbbb", lw=0.8)
    ax.text(0.02, y.mean() * 0.8, "No-skill level", ha="left", va="top", fontsize=7.5, color=GREY)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, min(1, top * 1.08))
    ax.legend(fontsize=8)
    save(fig, "fig07_precision_recall.png")


def warning_budget(pred):
    y = pred["flood"].to_numpy()
    shares = np.arange(0.01, 0.31, 0.01)
    fig, ax = plt.subplots(figsize=(4.8, 3.4))
    for name, style in STYLE.items():
        order = np.argsort(-pred[name].to_numpy(), kind="stable")
        caught = np.cumsum(y[order]) / y.sum()
        ax.plot(shares * 100, caught[(shares * len(y)).astype(int) - 1] * 100, lw=1.4, label=name, **style)
    ax.set_xlabel("City-days under alert (%)")
    ax.set_ylabel("Flood days detected (%)")
    ax.set_xlim(0, 30)
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    save(fig, "fig08_warning_budget.png")


def importance(results):
    items = sorted(results["importance_groups"].items(), key=lambda kv: kv[1]["mean"])
    fig, ax = plt.subplots(figsize=(5.4, 2.8))
    ax.barh([{"Soil and air": "Soil moisture and atmosphere"}.get(k, k) for k, _ in items], [v["mean"] for _, v in items],
            xerr=[v["sd"] for _, v in items], color=BLUE, height=0.62,
            error_kw=dict(lw=0.8, capsize=2))
    ax.axvline(0, color=DARK, lw=0.7)
    ax.set_xlabel("Decrease in average precision after permutation")
    save(fig, "fig09_importance.png")


def lead_time(results):
    leads = sorted(int(k) for k in results["lead_time"])
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.9))
    for ax, key, label in ((axes[0], "average_precision", "Average precision"),
                           (axes[1], "roc_auc", "ROC-AUC")):
        for name in ("Logistic regression", "Random forest", "XGBoost"):
            ax.plot(leads, [results["lead_time"][str(k)][name][key] for k in leads],
                    marker="o", ms=3.5, lw=1.4, label=name, **STYLE[name])
        ax.axhline(results["test"]["Climatology"][key], label="Climatology", lw=1.2, **STYLE["Climatology"])
        ax.set_xlabel("Lead time (days)")
        ax.set_ylabel(label)
        ax.set_xticks(leads)
    axes[0].set_ylim(0, None)
    axes[1].legend(fontsize=7.5)
    fig.tight_layout()
    save(fig, "fig10_warning_time.png")


def calibration(pred):
    y = pred["flood"].to_numpy()
    fig, ax = plt.subplots(figsize=(4.4, 3.8))
    top = 0
    for name, marker in (("Logistic regression", "s"), ("Random forest", "^"), ("XGBoost", "o")):
        p = pred[name].to_numpy()
        order = np.argsort(p, kind="stable")
        groups = np.array_split(order, 10)
        x = [p[g].mean() * 100 for g in groups]
        o = [y[g].mean() * 100 for g in groups]
        top = max(top, max(x), max(o))
        ax.plot(x, o, marker=marker, ms=4, lw=1.1, label=name, **STYLE[name])
    ax.plot([0, top * 1.05], [0, top * 1.05], color="#bbbbbb", lw=0.8)
    ax.set_xlabel("Mean predicted probability (%)")
    ax.set_ylabel("Observed frequency (%)")
    ax.legend(fontsize=8)
    save(fig, "fig11_calibration.png")


def case_series(pred, results):
    chosen = results["chosen_model"]
    pred = pred.copy()
    pred["date"] = pd.to_datetime(pred["date"])
    rain = pd.read_csv(DATA / "daily_rain_and_river.csv", parse_dates=["date"])
    city_names = ["Lokoja", "Ikeja"]
    fig, axes = plt.subplots(len(city_names), 1, figsize=(6.8, 4.2), sharex=True)
    for ax, city in zip(axes, city_names):
        p = pred[(pred["city"] == city) & (pred["date"].dt.year == 2024)].sort_values("date")
        ax.plot(p["date"], p[chosen] * 100, color=BLUE, lw=1.0, label="Predicted probability")
        floods = p[p["flood"] == 1]
        ax.scatter(floods["date"], floods[chosen] * 100, color=ORANGE, s=22, zorder=3, label="Reported flood")
        ax.set_title(f"{city}, 2024", fontsize=10)
        ax.set_ylabel("Probability (%)")
        ax.set_ylim(0, None)
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    save(fig, "fig12_case_cities.png")


def zones(results):
    z = results["by_zone"]
    names = sorted(z, key=lambda k: z[k]["roc_auc"])
    pos = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(5.8, 3.0))
    ax.barh(pos + 0.19, [z[n]["roc_auc"] for n in names], height=0.36, color=BLUE, label=results["chosen_model"])
    ax.barh(pos - 0.19, [z[n]["climatology_roc_auc"] for n in names], height=0.36, color="#b9b9b9", label="Climatology")
    ax.set_yticks(pos, [f"{n} (n = {z[n]['flood_days']})" for n in names])
    ax.set_xlim(0.5, 1.0)
    ax.set_xlabel("ROC-AUC, test period 2023–2025")
    ax.legend(fontsize=8, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
    save(fig, "fig13_zones.png")


def within_month(results):
    w = results["within_city_month"]
    names = sorted(w, key=lambda k: w[k]["auc"])
    pos = np.arange(len(names))
    x = np.array([w[n]["auc"] for n in names])
    low = x - np.array([w[n]["ci"][0] for n in names])
    high = np.array([w[n]["ci"][1] for n in names]) - x
    fig, ax = plt.subplots(figsize=(5.6, 2.9))
    ax.errorbar(x, pos, xerr=[low, high], fmt="o", color=BLUE, ms=5, lw=1.1, capsize=2.5)
    ax.axvline(0.5, color=DARK, ls="--", lw=0.9)
    ax.text(0.503, len(names) - 0.55, "Chance", fontsize=7.5, color=DARK)
    ax.set_yticks(pos, [n.replace("Previous day's", "Previous-day") for n in names])
    ax.set_ylim(-0.6, len(names) - 0.2)
    ax.set_xlim(0.45, 0.75)
    ax.set_xlabel("ROC-AUC within city and calendar month")
    save(fig, "fig14_within_month.png")


def main():
    FIG.mkdir(exist_ok=True)
    cities = pd.read_csv(DATA / "cities.csv")
    table = pd.read_pickle(DATA / "city_days_all_dates.pkl")
    table = table[table["date"].between("2016-01-01", "2025-12-31")]
    floods_city = pd.read_csv(DATA / "floods_by_city.csv")
    results = json.loads((RES / "results.json").read_text(encoding="utf-8"))
    pred = pd.read_csv(RES / "test_predictions.csv")
    study_map(cities, table)
    workflow()
    records_per_year(floods_city)
    seasonality(table)
    around_onset(table)
    curves(pred)
    warning_budget(pred)
    importance(results)
    lead_time(results)
    calibration(pred)
    case_series(pred, results)
    zones(results)
    within_month(results)


if __name__ == "__main__":
    main()
