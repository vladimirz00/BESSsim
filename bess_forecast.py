"""Price forecasts: load saved forecast fetches and cut out one delivery day.

Reads the Electricity Maps forecasts stored by bess_forecast_em.py (one forecast per hourly update).
Everything works on the long format
  fetched_at, target_time, price_eur_per_mwh
(fetched_at = when Electricity Maps made the forecast). The mock (bess_forecast_mock.py) has the same format.
"""

from pathlib import Path

import pandas as pd

from bess_data import TIMEZONE, check_day_prices

FORECAST_PATH = Path(__file__).parent / "data" / "forecasts_bg.csv"
FORECAST_SOURCE = "Electricity Maps forecast"


def load_forecasts():
    """All saved forecasts, timestamps in Bulgarian time. Empty DataFrame if none."""
    if not FORECAST_PATH.exists():
        return pd.DataFrame(columns=["fetched_at", "target_time", "price_eur_per_mwh"])
    df = pd.read_csv(FORECAST_PATH)
    df["fetched_at"] = pd.to_datetime(df["fetched_at_utc"], utc=True).dt.tz_convert(TIMEZONE)
    df["target_time"] = pd.to_datetime(df["target_time_utc"], utc=True).dt.tz_convert(TIMEZONE)
    return df[["fetched_at", "target_time", "price_eur_per_mwh"]]


def list_fetches(df_forecasts):
    """Fetch times, newest first."""
    return sorted(df_forecasts["fetched_at"].unique(), reverse=True)


def forecast_for_day(df_forecasts, fetched_at, delivery_date):
    """The forecast made at fetched_at for one delivery day, as a price Series like the actual prices.
    None if that fetch does not cover the whole day."""
    start = pd.Timestamp(delivery_date, tz=TIMEZONE)
    end = start + pd.DateOffset(days=1)
    df = df_forecasts[(df_forecasts["fetched_at"] == fetched_at)
                      & (df_forecasts["target_time"] >= start) & (df_forecasts["target_time"] < end)]
    if len(df) == 0:
        return None
    pd_forecast = pd.Series(df["price_eur_per_mwh"].to_numpy(), index=pd.DatetimeIndex(df["target_time"]),
                            name="forecast_eur")
    try:
        check_day_prices(pd_forecast, start, end)
    except AssertionError:
        return None
    return pd_forecast


def fetch_for_backtest_day(df_forecasts, delivery_date, cutoff_hour):
    """Cutoff rule: the most recent fetch made before cutoff_hour on the day before delivery,
    that covers the whole delivery day. None if there is no such fetch."""
    cutoff = pd.Timestamp(delivery_date, tz=TIMEZONE) - pd.DateOffset(days=1) + pd.Timedelta(hours=cutoff_hour)
    for fetched_at in list_fetches(df_forecasts):
        if fetched_at < cutoff and forecast_for_day(df_forecasts, fetched_at, delivery_date) is not None:
            return fetched_at
    return None
