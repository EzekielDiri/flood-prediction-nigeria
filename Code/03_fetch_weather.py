"""Download daily weather (ERA5 based) and river discharge (GloFAS) for every city.

Open-Meteo limits free use per minute, hour and day, so each city is saved as soon as it
arrives and the script waits whenever a limit is reached. Running it again resumes.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Data"
OUT = DATA / "weather"
START, END = "2015-12-01", "2025-12-31"

SOURCES = {
    "weather": ("https://archive-api.open-meteo.com/v1/archive",
                "precipitation_sum,precipitation_hours,temperature_2m_mean,"
                "relative_humidity_2m_mean,et0_fao_evapotranspiration,"
                "soil_moisture_0_to_7cm_mean,soil_moisture_7_to_28cm_mean"),
    "river": ("https://flood-api.open-meteo.com/v1/flood", "river_discharge"),
}


def say(text):
    print(f"{datetime.now():%H:%M:%S} {text}", flush=True)


def fetch(base, variables, lat, lon):
    query = {"latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
             "daily": variables}
    if "archive" in base:
        query["timezone"] = "Africa/Lagos"
    req = urllib.request.Request(base + "?" + urllib.parse.urlencode(query),
                                 headers={"User-Agent": "research-script"})
    return json.load(urllib.request.urlopen(req, timeout=180))


def wait_seconds(reason):
    now = datetime.now(timezone.utc)
    low = reason.lower()
    if "minut" in low:
        return 65
    if "hour" in low:
        nxt = (now + timedelta(hours=1)).replace(minute=1, second=0, microsecond=0)
        return (nxt - now).total_seconds()
    if "daily" in low or "tomorrow" in low:
        nxt = (now + timedelta(days=1)).replace(hour=0, minute=3, second=0, microsecond=0)
        return (nxt - now).total_seconds()
    return 300


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cities = pd.read_csv(DATA / "cities.csv")
    kinds = sys.argv[1:] or ["weather", "river"]
    for kind in kinds:
        base, variables = SOURCES[kind]
        for c in cities.itertuples():
            target = OUT / f"{kind}_{c.city.replace(' ', '_')}.json"
            if target.exists():
                continue
            failures = 0
            while True:
                try:
                    payload = fetch(base, variables, c.lat, c.lon)
                    target.write_text(json.dumps(payload), encoding="utf-8")
                    say(f"saved {kind} {c.city}")
                    time.sleep(8)
                    break
                except urllib.error.HTTPError as e:
                    reason = e.read().decode("utf-8", "replace")[:200]
                    if e.code == 429:
                        pause = wait_seconds(reason)
                        say(f"limit reached ({reason.strip()}); waiting {pause / 60:.0f} min")
                        time.sleep(pause)
                    else:
                        failures += 1
                        say(f"error {e.code} for {c.city}: {reason}")
                        if failures >= 5:
                            raise
                        time.sleep(60)
                except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
                    failures += 1
                    say(f"network problem for {c.city}: {e}")
                    if failures >= 8:
                        raise
                    time.sleep(60)
        say(f"all {kind} files present")


if __name__ == "__main__":
    main()
