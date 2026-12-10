"""Locate the 36 state capitals and Abuja, then match flood records to each city."""
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"

# (city name used for the search, state, geopolitical zone)
CAPITALS = [
    ("Umuahia", "Abia", "South East"), ("Yola", "Adamawa", "North East"),
    ("Uyo", "Akwa Ibom", "South South"), ("Awka", "Anambra", "South East"),
    ("Bauchi", "Bauchi", "North East"), ("Yenagoa", "Bayelsa", "South South"),
    ("Makurdi", "Benue", "North Central"), ("Maiduguri", "Borno", "North East"),
    ("Calabar", "Cross River", "South South"), ("Asaba", "Delta", "South South"),
    ("Abakaliki", "Ebonyi", "South East"), ("Benin City", "Edo", "South South"),
    ("Ado-Ekiti", "Ekiti", "South West"), ("Enugu", "Enugu", "South East"),
    ("Gombe", "Gombe", "North East"), ("Owerri", "Imo", "South East"),
    ("Dutse", "Jigawa", "North West"), ("Kaduna", "Kaduna", "North West"),
    ("Kano", "Kano", "North West"), ("Katsina", "Katsina", "North West"),
    ("Birnin Kebbi", "Kebbi", "North West"), ("Lokoja", "Kogi", "North Central"),
    ("Ilorin", "Kwara", "North Central"), ("Ikeja", "Lagos", "South West"),
    ("Lafia", "Nasarawa", "North Central"), ("Minna", "Niger", "North Central"),
    ("Abeokuta", "Ogun", "South West"), ("Akure", "Ondo", "South West"),
    ("Osogbo", "Osun", "South West"), ("Ibadan", "Oyo", "South West"),
    ("Jos", "Plateau", "North Central"), ("Port Harcourt", "Rivers", "South South"),
    ("Sokoto", "Sokoto", "North West"), ("Jalingo", "Taraba", "North East"),
    ("Damaturu", "Yobe", "North East"), ("Gusau", "Zamfara", "North West"),
    ("Abuja", "Federal Capital Territory", "North Central"),
]
RADIUS_KM = 25


def geocode(name):
    url = "https://geocoding-api.open-meteo.com/v1/search?" + urllib.parse.urlencode(
        {"name": name, "count": 10, "countryCode": "NG", "language": "en"})
    req = urllib.request.Request(url, headers={"User-Agent": "research-script"})
    return json.load(urllib.request.urlopen(req, timeout=60)).get("results", [])


def km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def main():
    path = DATA / "cities.csv"
    if not path.exists():
        rows = []
        for name, state, zone in CAPITALS:
            hits = geocode(name)
            same_state = [h for h in hits if state.split()[0].lower() in h.get("admin1", "").lower()]
            pool = same_state or hits
            if not pool:
                raise SystemExit(f"no location found for {name}")
            best = max(pool, key=lambda h: h.get("population", 0))
            rows.append(dict(city=name, state=state, zone=zone, lat=best["latitude"],
                             lon=best["longitude"], matched=best["name"],
                             matched_state=best.get("admin1", ""),
                             population=best.get("population")))
            time.sleep(0.3)
        pd.DataFrame(rows).to_csv(path, index=False)
    cities = pd.read_csv(path)

    floods = pd.read_csv(DATA / "floods_nigeria_region.csv")
    matched = []
    for c in cities.itertuples():
        d = km(c.lat, c.lon, floods["lat"].values, floods["lon"].values)
        hit = floods.loc[d <= RADIUS_KM].copy()
        hit["city"] = c.city
        hit["distance_km"] = d[d <= RADIUS_KM].round(2)
        matched.append(hit)
    m = pd.concat(matched, ignore_index=True)
    m.to_csv(DATA / "floods_by_city.csv", index=False)

    print(cities[["city", "state", "lat", "lon", "matched", "matched_state"]].to_string(index=False))
    days = m.drop_duplicates(["city", "flood_start_date"]).copy()
    days["year"] = days["flood_start_date"].str[:4].astype(int)
    table = days.pivot_table(index="city", columns="year", values="uuid", aggfunc="count", fill_value=0)
    table = table.loc[:, table.columns >= 2012]
    table["total"] = table.sum(axis=1)
    print(table.sort_values("total", ascending=False).to_string())
    print("records matched:", len(m), "unique records:", m["uuid"].nunique(), "city-days:", len(days))


if __name__ == "__main__":
    main()
