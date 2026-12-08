"""Electricity Maps day-ahead price forecasts for Bulgaria: fetch, and keep every forecast in one file.

Electricity Maps publishes a new BG price forecast once an hour (15-minute values, 72 hours ahead).
Each forecast is stored once, under the time Electricity Maps made it (its `updatedAt`), in
data/forecasts_bg.csv, long format (same as the mock):
  fetched_at_utc, target_time_utc, price_eur_per_mwh

Sources:
  - the API (key ELECTRICITYMAPS_API_KEY in .env locally, or in the host's secrets online)
  - the files of the separate forecast collector (em_data/<day>/run_*.jsonl.gz), for the history

Run:
  .venv\\Scripts\\python bess_forecast_em.py                          fetch the latest forecast
  .venv\\Scripts\\python bess_forecast_em.py --import-collector DIR   add everything the collector saved
"""

import argparse
import gzip
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

STORE_PATH = Path(__file__).parent / "data" / "forecasts_bg.csv"
API_URL = "https://api.electricitymaps.com/v4/price-day-ahead/forecast"
ZONE = "BG"
COLUMNS = ["fetched_at_utc", "target_time_utc", "price_eur_per_mwh"]


def forecast_rows(points):
    """One API response's points -> rows of the store. The forecast time is when Electricity Maps last
    updated it (the newest updatedAt), so the same forecast seen twice is stored once."""
    if not points:
        return pd.DataFrame(columns=COLUMNS)
    issued = max(pd.Timestamp(p["updatedAt"]) for p in points).floor("s")  # the file keeps whole seconds
    return pd.DataFrame({
        "fetched_at_utc": issued,
        "target_time_utc": pd.to_datetime([p["datetime"] for p in points], utc=True),
        "price_eur_per_mwh": [float(p["value"]) for p in points],
    })


def fetch_latest():
    """The current BG price forecast from the API (15-minute values, 72 hours)."""
    load_dotenv()
    key = os.getenv("ELECTRICITYMAPS_API_KEY")
    if not key:
        raise RuntimeError("No ELECTRICITYMAPS_API_KEY in .env / environment")
    query = urllib.parse.urlencode({"zone": ZONE, "horizonHours": 72, "temporalGranularity": "15_minutes"})
    req = urllib.request.Request(f"{API_URL}?{query}", headers={"auth-token": key, "User-Agent": "bess-dashboard"})
    with urllib.request.urlopen(req, timeout=30) as r:
        body = json.loads(r.read().decode("utf-8"))
    return forecast_rows(body.get("data") or [])


def read_collector(em_dir, last_hours=None):
    """Every BG price forecast the collector saved (or only in the files it wrote in the last `last_hours`)."""
    frames = []
    since = time.time() - last_hours * 3600 if last_hours else 0
    for path in sorted(Path(em_dir).glob("*/run_*.jsonl.gz")):
        if path.stat().st_mtime < since:
            continue
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                for line in f:
                    rec = json.loads(line)
                    if rec.get("zone") == ZONE and rec.get("signal") == "price-day-ahead" and rec.get("status") == 200:
                        frames.append(forecast_rows(rec["response"].get("data") or []))
        except (EOFError, OSError, json.JSONDecodeError):  # the file the collector is writing right now
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=COLUMNS)


def load_store():
    if not STORE_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)
    df = pd.read_csv(STORE_PATH)
    df["fetched_at_utc"] = pd.to_datetime(df["fetched_at_utc"], utc=True)
    df["target_time_utc"] = pd.to_datetime(df["target_time_utc"], utc=True)
    return df


def add_to_store(df_new):
    """Add forecasts to the store. A forecast seen several times (the collector saves it every ~10 minutes as
    its window moves on) is kept once, with all the periods it covered. Returns the number of new forecasts."""
    df_old = load_store()
    before = set(df_old["fetched_at_utc"])
    df = pd.concat([df_old, df_new], ignore_index=True)
    df = (df.drop_duplicates(["fetched_at_utc", "target_time_utc"], keep="last")
            .sort_values(["fetched_at_utc", "target_time_utc"]))
    STORE_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(STORE_PATH, index=False, date_format="%Y-%m-%dT%H:%M:%SZ")
    return len(set(df["fetched_at_utc"]) - before)


def update_store():
    """Fetch the latest forecast and store it if it is new. Returns the number of new forecasts (0 or 1)."""
    return add_to_store(fetch_latest())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--import-collector", metavar="DIR", help="the collector's em_data folder")
    args = ap.parse_args()
    if args.import_collector:
        n = add_to_store(read_collector(args.import_collector))
        print(f"Imported {n} new forecast(s) from the collector")
    else:
        n = update_store()
        print(f"{n} new forecast(s)")
    df = load_store()
    print(f"Store: {df['fetched_at_utc'].nunique()} forecasts, {len(df)} rows -> {STORE_PATH}")
