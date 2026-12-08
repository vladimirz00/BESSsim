"""ENTSO-E day-ahead prices for Bulgaria: fetch, check, and cache to a local CSV file.

The fetch-and-check logic is the user's (bess_entsoe_data_loading.ipynb).
The checks were moved into check_day_prices() so the same checks run on single days
and on every day of a bulk download. Logic and messages are unchanged.
"""

import os
import warnings
from pathlib import Path

import pandas as pd
from bs4 import XMLParsedAsHTMLWarning
from dotenv import load_dotenv
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

BIDDING_ZONE = "BG"
TIMEZONE = "Europe/Sofia"
FIRST_DAY = "2025-10-02"  # first full 15-minute day in Bulgarian time (see decisions cell)
CACHE_PATH = Path(__file__).parent / "data" / "prices_bg_day_ahead.csv"


def get_client():
    """Client with the API key from .env (locally) or from the host's environment variables (online)."""
    load_dotenv()
    ENTSOE_API_KEY = os.getenv("ENTSOE_API_KEY")
    assert ENTSOE_API_KEY is not None, "ENTSOE_API_KEY not found"
    return EntsoePandasClient(api_key=ENTSOE_API_KEY)


def check_day_prices(pd_qh_prices, start, end):
    """The user's checks for one trading day. Stops with an error if the day is not usable."""

    # Every gap between timestamps is exactly 15 minutes
    gaps = pd_qh_prices.index[1:] - pd_qh_prices.index[:-1]
    assert (gaps == pd.Timedelta(minutes=15)).all(), "Not all periods are 15 minutes"

    # Day is complete: starts at midnight, ends at the last quarter-hour before the next midnight
    assert pd_qh_prices.index[0] == start, "Day does not start at midnight"
    assert pd_qh_prices.index[-1] == end - pd.Timedelta(minutes=15), "Day does not end at 23:45"

    # No missing prices
    assert pd_qh_prices.isna().sum() == 0, "Missing prices"


def fetch_day_prices_entsoe(client, delivery_date):
    """The user's single-day fetch, straight from the API (no cache)."""

    # 1. Start and end of the Bulgarian trading day
    start = pd.Timestamp(delivery_date, tz=TIMEZONE)
    end = start + pd.DateOffset(days=1)

    # 1.1 Only use data after the switch to 15 minute day periods
    assert start >= pd.Timestamp(FIRST_DAY, tz=TIMEZONE), "Only dates from 2 Oct 2025 (15-minute periods)"

    # 2. Fetch from ENTSO-E
    pd_qh_prices = client.query_day_ahead_prices(BIDDING_ZONE, start=start, end=end)

    # 3. Remove the first period of the next day
    pd_qh_prices = pd_qh_prices[pd_qh_prices.index < end]

    # 4. Checks
    check_day_prices(pd_qh_prices, start, end)

    return pd_qh_prices


def fetch_period_prices_entsoe(client, first_day, last_day):
    """All prices from first_day 00:00 to last_day 24:00 (Bulgarian time) in one request.
    entsoe-py splits long requests into yearly chunks by itself. Days are not checked here."""
    start = pd.Timestamp(first_day, tz=TIMEZONE)
    end = pd.Timestamp(last_day, tz=TIMEZONE) + pd.DateOffset(days=1)

    pd_prices = client.query_day_ahead_prices(BIDDING_ZONE, start=start, end=end)
    pd_prices = pd_prices[pd_prices.index < end]

    # A chunk boundary could return the same timestamp twice - keep one
    pd_prices = pd_prices[~pd_prices.index.duplicated(keep="first")]
    return pd_prices


def split_and_check_days(pd_prices):
    """Run the checks on every trading day. Returns (prices of the days that pass, list of failed days)."""
    list_pd_good_days = []
    list_failed_days = []

    for delivery_date in sorted(set(pd_prices.index.date)):
        start = pd.Timestamp(delivery_date, tz=TIMEZONE)
        end = start + pd.DateOffset(days=1)
        pd_day = pd_prices[(pd_prices.index >= start) & (pd_prices.index < end)]

        try:
            check_day_prices(pd_day, start, end)
            list_pd_good_days.append(pd_day)
        except AssertionError as error:
            list_failed_days.append((str(delivery_date), str(error)))

    pd_good = pd.concat(list_pd_good_days) if list_pd_good_days else pd_prices.iloc[0:0]
    return pd_good, list_failed_days


def save_price_cache(pd_prices):
    """Save in UTC: one unambiguous timestamp per row, also on clock-change days."""
    CACHE_PATH.parent.mkdir(exist_ok=True)
    df = pd_prices.tz_convert("UTC").rename("price_eur").to_frame()
    df.index.name = "timestamp_utc"
    df.to_csv(CACHE_PATH)


def load_price_cache():
    """All cached prices as a Series in Bulgarian time, or None if there is no cache yet."""
    if not CACHE_PATH.exists():
        return None
    df = pd.read_csv(CACHE_PATH)
    index = pd.to_datetime(df["timestamp_utc"], utc=True).dt.tz_convert(TIMEZONE)
    return pd.Series(df["price_eur"].to_numpy(), index=pd.DatetimeIndex(index), name="price_eur")


def update_price_cache(client):
    """Download every day that is not cached yet, up to tomorrow (if already published), and save.
    Returns (all cached prices, list of new days added, list of failed days)."""
    pd_cached = load_price_cache()

    if pd_cached is None:
        first_missing_day = pd.Timestamp(FIRST_DAY).date()
    else:
        first_missing_day = pd_cached.index[-1].date() + pd.Timedelta(days=1)

    # Day-ahead prices for tomorrow are published around 13:00 CET
    tomorrow = (pd.Timestamp.now(tz=TIMEZONE) + pd.DateOffset(days=1)).date()
    if first_missing_day > tomorrow:
        return pd_cached, [], []

    try:
        pd_new = fetch_period_prices_entsoe(client, first_missing_day, tomorrow)
    except NoMatchingDataError:
        return pd_cached, [], []

    pd_new_good, list_failed_days = split_and_check_days(pd_new)
    list_new_days = sorted({str(d) for d in pd_new_good.index.date})

    if len(pd_new_good) > 0:
        pd_all = pd_new_good if pd_cached is None else pd.concat([pd_cached, pd_new_good])
        save_price_cache(pd_all)
    else:
        pd_all = pd_cached

    return pd_all, list_new_days, list_failed_days


def load_day_prices(pd_all_prices, delivery_date):
    """One trading day from the cached prices, checked again before it goes into a model."""
    start = pd.Timestamp(delivery_date, tz=TIMEZONE)
    end = start + pd.DateOffset(days=1)
    pd_qh_prices = pd_all_prices[(pd_all_prices.index >= start) & (pd_all_prices.index < end)]
    assert len(pd_qh_prices) > 0, f"No cached prices for {delivery_date}"
    check_day_prices(pd_qh_prices, start, end)
    return pd_qh_prices
