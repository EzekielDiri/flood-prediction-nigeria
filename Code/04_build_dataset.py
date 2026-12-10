"""Turn the downloads into one table with a row for every city on every day."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
FIRST_DAY, LAST_DAY = "2016-01-01", "2025-12-31"
CLIMATE_END = "2021-12-31"  # local reference statistics use training years only
RADII = (15, 25, 50)


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def read_daily(kind, city):
    raw = json.loads((DATA / "weather" / f"{kind}_{city.replace(' ', '_')}.json").read_text(encoding="utf-8"))
    d = pd.DataFrame(raw["daily"])
    d["date"] = pd.to_datetime(d.pop("time"))
    return d.set_index("date")


def city_frame(c):
    w = read_daily("weather", c.city).join(read_daily("river", c.city), how="left")
    w = w.apply(pd.to_numeric, errors="coerce")
    rain = w["precipitation_sum"]
    f = pd.DataFrame(index=w.index)
    f["rain_1d"] = rain
    for n in (3, 7, 14, 30):
        f[f"rain_{n}d"] = rain.rolling(n, min_periods=n).sum()
    f["rain_max_7d"] = rain.rolling(7, min_periods=7).max()
    f["rain_hours_3d"] = w["precipitation_hours"].rolling(3, min_periods=3).sum()
    # antecedent precipitation index: recent days weigh more
    weights = 0.9 ** np.arange(29, -1, -1)
    f["rain_index"] = rain.rolling(30, min_periods=30).apply(lambda x: float(np.dot(x, weights)), raw=True)

    ref = f.loc[:CLIMATE_END]
    f["rain_3d_local"] = f["rain_3d"] / ref["rain_3d"].quantile(0.99)
    f["rain_30d_local"] = f["rain_30d"] / ref["rain_30d"].quantile(0.99)

    f["soil_top"] = w["soil_moisture_0_to_7cm_mean"]
    f["soil_deep"] = w["soil_moisture_7_to_28cm_mean"]
    f["humidity_3d"] = w["relative_humidity_2m_mean"].rolling(3, min_periods=3).mean()
    f["temperature_3d"] = w["temperature_2m_mean"].rolling(3, min_periods=3).mean()
    f["evaporation_7d"] = w["et0_fao_evapotranspiration"].rolling(7, min_periods=7).sum()

    q = w["river_discharge"].clip(lower=0)
    q_ref = np.sort(q.loc["2016-01-01":CLIMATE_END].dropna().values)
    f["river_log"] = np.log1p(q)
    f["river_vs_normal"] = np.log1p(q) - np.log1p(np.median(q_ref))
    f["river_percentile"] = np.where(q.notna(), np.searchsorted(q_ref, q, side="right") / len(q_ref), np.nan)
    f["river_change_7d"] = np.log1p(q) - np.log1p(q.shift(7))
    return f


def main():
    cities = pd.read_csv(DATA / "cities.csv")
    floods = pd.read_csv(DATA / "floods_nigeria_region.csv", parse_dates=["flood_start_date"])
    frames, daily_raw = [], []
    for c in cities.itertuples():
        f = city_frame(c)
        dist = km(c.lat, c.lon, floods["lat"].values, floods["lon"].values)
        for r in RADII:
            days = pd.DatetimeIndex(floods.loc[dist <= r, "flood_start_date"].unique())
            f[f"flood_{r}km"] = f.index.isin(days).astype(int)
        f["city"], f["state"], f["zone"], f["lat"], f["lon"] = c.city, c.state, c.zone, c.lat, c.lon
        frames.append(f)
        w = read_daily("weather", c.city)[["precipitation_sum"]].join(read_daily("river", c.city))
        w["city"] = c.city
        daily_raw.append(w)
    table = pd.concat(frames).rename_axis("date").reset_index()
    table.to_pickle(DATA / "city_days_all_dates.pkl")
    pd.concat(daily_raw).rename_axis("date").reset_index().to_csv(DATA / "daily_rain_and_river.csv", index=False)

    study = table[table["date"].between(FIRST_DAY, LAST_DAY)]
    print(f"cities: {study['city'].nunique()}  city-days: {len(study):,}")
    for r in RADII:
        y = study.groupby(study["date"].dt.year)[f"flood_{r}km"].sum()
        print(f"{r} km flood days: {int(y.sum())}  by year: {y.to_dict()}")
    missing = study.isna().mean()
    print("share missing:", missing[missing > 0].round(4).to_dict())


if __name__ == "__main__":
    main()
