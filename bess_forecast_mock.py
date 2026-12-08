"""MOCK price forecasts for testing the dashboard until the real forecast API is connected.

48 forecast "fetches", one per hour, ending at the latest full hour. Each fetch forecasts the next 72 hours
at 15-minute resolution. NOT real forecasts: built from actual prices plus noise.

  forecast = actual price (or the price one week earlier, where no actual exists yet),
             shifted by a random timing error of up to 1 hour,
             x (1 + a per-fetch bias),
             + smooth noise that grows with how far ahead the forecast is.

Saved to data/forecasts_mock.csv in long format:
  fetched_at_utc, target_time_utc, price_eur_per_mwh
Run:  .venv\\Scripts\\python bess_forecast_mock.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from bess_data import TIMEZONE, load_price_cache

MOCK_PATH = Path(__file__).parent / "data" / "forecasts_mock.csv"
HORIZON_HOURS = 72  # the real forecast covers 72 hours
NUMBER_OF_FETCHES = 48  # one per hour
SEED = 42


def make_mock_forecasts(now=None):
    rng = np.random.default_rng(SEED)
    pd_actual = load_price_cache()

    now = pd.Timestamp.now(tz=TIMEZONE) if now is None else now
    last_fetch = now.floor("h")
    fetch_times = pd.date_range(end=last_fetch, periods=NUMBER_OF_FETCHES, freq="h")

    rows = []
    for fetched_at in fetch_times:
        targets = pd.date_range(fetched_at, periods=HORIZON_HOURS * 4, freq="15min")

        # base: actual price, or one week earlier where the actual price is not known yet
        base = pd_actual.reindex(targets)
        week_before = pd_actual.reindex(targets - pd.Timedelta(days=7)).to_numpy()
        base = np.where(np.isnan(base.to_numpy()), week_before, base.to_numpy())
        base = pd.Series(base).ffill().bfill().to_numpy()

        # timing error: whole forecast shifted by up to 1 hour (in 15-min steps)
        shift = rng.choice([-4, -2, 0, 0, 0, 2, 4])
        base = np.roll(base, shift)

        # per-fetch bias and smooth noise that grows with lead time
        lead_hours = np.arange(len(targets)) / 4
        bias = rng.normal(0, 0.04)
        noise = np.zeros(len(targets))
        for i in range(1, len(targets)):
            noise[i] = 0.92 * noise[i - 1] + rng.normal(0, 1)
        noise = noise / noise.std() if noise.std() > 0 else noise
        level = np.abs(base).mean()
        sd = level * (0.03 + 0.0015 * lead_hours)

        forecast = base * (1 + bias) + noise * sd

        rows.append(pd.DataFrame({
            "fetched_at_utc": fetched_at.tz_convert("UTC"),
            "target_time_utc": targets.tz_convert("UTC"),
            "price_eur_per_mwh": np.round(forecast, 2),
        }))

    df = pd.concat(rows, ignore_index=True)
    MOCK_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(MOCK_PATH, index=False)
    return df


if __name__ == "__main__":
    df = make_mock_forecasts()
    print(f"{df['fetched_at_utc'].nunique()} fetches, {len(df)} rows -> {MOCK_PATH}")
