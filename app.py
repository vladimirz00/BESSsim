"""BESS Simulator dashboard - Streamlit port of claude_design_prototype (VS Code light style).
Run:  .venv\\Scripts\\streamlit run app.py
"""

import contextlib
import html
import io
import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from bess_data import CACHE_PATH, TIMEZONE, get_client, load_price_cache, update_price_cache
from bess_forecast_em import add_to_store, read_collector
from bess_forecast import (FORECAST_PATH, FORECAST_SOURCE, fetch_for_backtest_day, forecast_for_day,
                           list_fetches, load_forecasts)
from bess_models import simulate_day_greedy_heuristic, simulate_day_linear_programming_optimization
from bess_results import day_numbers, efficiencies, period_numbers, value_schedule

st.set_page_config(page_title="BESS Simulator", page_icon="🔋", layout="wide", initial_sidebar_state="collapsed")

# ===================================================================== constants
BLUE = "#005FB8"  # UI accent (buttons, sliders)
# model colours, after the SolarPower Europe palette
INDIGO, YELLOW = "#4B44A0", "#DFA21E"
PLOT_BG = "#F1F0FA"  # light purple plot area of the charts
TEXT, TEXT2, BORDER, SIDE = "#3B3B3B", "#616161", "#E5E5E5", "#F8F8F8"
PRICE, PRICE_BG, GRID = "#3B3B3B", "#CFCDE0", "#FFFFFF"
FONT = "'Segoe UI', -apple-system, system-ui, sans-serif"

MODELS = {
    "LP": {"name": "LP Model", "colour": INDIGO, "fn": simulate_day_linear_programming_optimization},
    "Greedy": {"name": "Greedy Model", "colour": YELLOW, "fn": simulate_day_greedy_heuristic},
}

# key, label, min, max, step, default, format
# key, label, unit, minimum, maximum, step, default, format
#   maximum None  -> number field only (no upper limit, so no slider)
#   maximum "cap" -> slider from the minimum up to the battery capacity
PARAM_SPECS = [
    ("power", "Power", "MW", 0.1, None, 0.5, 1.0, "%g"),
    ("capacity", "Energy capacity", "MWh", 0.1, None, 0.5, 2.0, "%g"),
    ("efficiency", "Round-trip efficiency", "%", 50, 100, 1, 90, "%d"),
    ("dod", "Depth of discharge", "%", 10, 100, 5, 80, "%d"),
    ("degradation", "Degradation", "€/cycle", 0, None, 1, 15, "%d"),
]

# Set by the depth of discharge, shown read-only under it (key, label, unit)
SOC_FROM_DOD = [("soc_min", "SoC min", "MWh"), ("soc_max", "SoC max", "MWh"), ("soc_start", "Start SoC", "MWh")]


def soc_from_dod(capacity, dod):
    """The usable band sits in the middle of the battery: equal reserve at the bottom and the top.
    Start SoC = SoC min (the models assume the day starts empty)."""
    lo, hi = capacity * (1 - dod / 100) / 2, capacity * (1 + dod / 100) / 2
    return {"soc_min": round(lo, 4), "soc_max": round(hi, 4), "soc_start": round(lo, 4)}


def dod_of(v):
    """Depth of discharge of saved parameters (older runs stored only SoC min / max)."""
    return v["dod"] if "dod" in v else round((v["soc_max"] - v["soc_min"]) / v["capacity"] * 100)


ENTSOE_URL = ("https://transparency.entsoe.eu/transmission-domain/r2/dayAheadPrices/show?areaType=BZN"
              "&biddingZone.values=CTY|10YCA-BULGARIA-R!BZN|10YCA-BULGARIA-R")
EMAPS_URL = "https://app.electricitymaps.com/zone/BG"

USER_DIR = Path(__file__).parent / "data" / "user"
RUNS_PATH = USER_DIR / "runs.json"
SCHEDULES_PATH = USER_DIR / "schedules.json"

TODAY = pd.Timestamp.now(tz=TIMEZONE).normalize()
GATE_HOUR = 13  # SDAC gate closure 12:00 CET = 13:00 Bulgarian time, the day before delivery
# New schedules are for the next auction still open: tomorrow before 13:00, the day after tomorrow from 13:00
DELIVERY_DAY = (TODAY + pd.DateOffset(days=1 if pd.Timestamp.now(tz=TIMEZONE).hour < GATE_HOUR else 2)).date()

# ===================================================================== state
ss = st.session_state


def persistent_defaults():
    """Widget values that must survive switching modes (Streamlit drops the state of widgets not drawn)."""
    d = {}
    for key, _, _, lo, hi, step, default, _ in PARAM_SPECS:
        d[f"p_{key}_s"] = default
        d[f"p_{key}_n"] = default
    for m in MODELS:
        d[f"run_model_{m}"] = True
    d["show_models"] = list(MODELS)
    d["use_forecast"] = True
    d["cutoff"] = "11:00"
    d["da_model"] = "LP"
    d["show_other_fetches"] = True
    d["run_name"] = ""
    d["bess_name"] = ""
    d["result_tab"] = "Perfect foresight"
    return d


def init_state():
    for k, v in persistent_defaults().items():
        ss[k] = ss[k] if k in ss else v  # re-assigning keeps a widget's value alive while it isn't drawn
    if "period_range" in ss:
        ss.period_range = ss.period_range
    if "init" in ss:
        return
    ss.init = True
    ss.log = []
    ss.draft = None


init_state()


def log(line):
    ss.log.append(line)
    ss.log = ss.log[-200:]


def read_json(path):
    return json.loads(path.read_text()) if path.exists() else []


def write_json(path, data):
    USER_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))


# ===================================================================== data
@st.cache_data(ttl=3600, show_spinner="Fetching latest ENTSO-E prices…")
def refresh_prices(token):
    """Update the local price cache from ENTSO-E (only missing days). Runs at most once an hour."""
    error = None
    try:
        pd_all, new_days, failed = update_price_cache(get_client())
    except Exception as e:  # no key / API down: use what is cached
        pd_all, new_days, failed, error = load_price_cache(), [], [], str(e)
    return pd_all, new_days, failed, pd.Timestamp.now(tz=TIMEZONE), error


COLLECTOR_DIR = Path.home() / "Desktop" / "electricitymaps_api" / "em_data"  # local only; replaced by a scheduled job when hosted


@st.cache_data(ttl=600, show_spinner=False)
def refresh_forecasts(token):
    """Add new forecasts from the local collector's files (it is the only caller of the API for now, to stay
    under the key's rate limit). At most every 10 minutes."""
    if not COLLECTOR_DIR.exists():  # online: no collector, the stored forecasts are used as they are
        return 0, None
    try:
        return add_to_store(read_collector(COLLECTOR_DIR, last_hours=2)), None
    except Exception as e:  # unreadable files: use what is stored
        return 0, str(e)


@st.cache_data(show_spinner=False)
def get_forecasts(mtime):
    return load_forecasts()


def forecast_mtime():
    return FORECAST_PATH.stat().st_mtime if FORECAST_PATH.exists() else 0


@st.fragment(run_every=300)
def forecast_watch():
    """Every 5 minutes: check for a new forecast; when one has come in, redraw the whole page."""
    refresh_forecasts(ss.refresh_token)
    if forecast_mtime() != ss.get("fc_mtime"):
        st.rerun(scope="app")


ss.setdefault("refresh_token", 0)
pd_all, new_days, failed_days, fetched_time, fetch_error = refresh_prices(ss.refresh_token)
if "startup_logged" not in ss:
    ss.startup_logged = True
    if fetch_error:
        log(f"ENTSO-E fetch failed ({fetch_error[:80]}) · using cached prices")
    else:
        log(f"Fetched ENTSO-E day-ahead prices (BG) · {len(new_days)} new day(s) · data until "
            f"{pd_all.index[-1]:%Y-%m-%d}")

fc_new, fc_error = refresh_forecasts(ss.refresh_token)
if fc_error and not ss.get("fc_error_logged"):
    ss.fc_error_logged = True
    log(f"Electricity Maps fetch failed ({fc_error[:80]}) · using stored forecasts")
ss.fc_mtime = forecast_mtime()
df_fc = get_forecasts(ss.fc_mtime)
fc_last = df_fc["fetched_at"].max() if len(df_fc) else None
actual_days = sorted(set(pd_all.index.date))
FIRST_DATA_DAY, LAST_DATA_DAY = actual_days[0], actual_days[-1]


def actual_day(day):
    start = pd.Timestamp(day, tz=TIMEZONE)
    s = pd_all[(pd_all.index >= start) & (pd_all.index < start + pd.DateOffset(days=1))]
    return s if len(s) else None


# ===================================================================== parameters → model inputs
def current_params():
    v = {key: float(ss[f"p_{key}_n"]) for key, *_ in PARAM_SPECS}
    v.update(soc_from_dod(v["capacity"], v["dod"]))
    return v


def model_params(v):
    cap = v["capacity"]
    return dict(
        BESS_POWER_MW=v["power"], BESS_DESIGN_CAPACITY_MWh=cap,
        BESS_ROUND_TRIP_EFFICIENCY=v["efficiency"] / 100,
        BESS_SOC_MIN=v["soc_min"] / cap, BESS_SOC_MAX=v["soc_max"] / cap,
        bess_soc_initial_MWh=v["soc_start"], DEGRADATION_COST_CYCLE_EUR=v["degradation"],
        CYCLE_BUDGET_PER_DAY=100, PERIOD_HOUR_VALUE_h=0.25,
    )


def params_problem(v):
    if not (0 <= v["soc_min"] <= v["soc_start"] <= v["soc_max"] <= v["capacity"]):
        return "Parameters need 0 ≤ SoC min ≤ Start SoC ≤ SoC max ≤ Capacity"
    return None


@st.cache_data(max_entries=20000, show_spinner=False)
def run_model(model, pd_prices, params_items):
    with contextlib.redirect_stdout(io.StringIO()):  # the LP prints its status
        return MODELS[model]["fn"](pd_prices, **dict(params_items))


# ===================================================================== backtest computation
def compute_backtest(spec):
    v = spec["params"]
    P = model_params(v)
    items = tuple(sorted(P.items()))
    d0, d1 = date.fromisoformat(spec["from"]), date.fromisoformat(spec["to"])
    days = [d for d in actual_days if d0 <= d <= d1]
    out = {"days": days, "pf": {}, "fc": {}, "fc_days": {}, "P": P}
    for m in spec["models"]:
        out["pf"][m] = {d: run_model(m, actual_day(d), items) for d in days}
    if spec.get("use_forecast"):
        # benchmark for the forecast days: the optimum = LP with perfect foresight, also when LP isn't a run model
        out["opt"] = out["pf"]["LP"] if "LP" in out["pf"] else {d: run_model("LP", actual_day(d), items) for d in days}
        cutoff_h = int(spec["cutoff"].split(":")[0])
        for d in days:
            fetched = fetch_for_backtest_day(df_fc, d, cutoff_h)
            if fetched is not None:
                out["fc_days"][d] = (fetched, forecast_for_day(df_fc, fetched, d))
        for m in spec["models"]:
            out["fc"][m] = {}
            for d, (fetched, pd_f) in out["fc_days"].items():
                sched = run_model(m, pd_f, items)
                out["fc"][m][d] = {"schedule": sched, "realised": value_schedule(sched, actual_day(d), P)}
    return out


def pf_totals(bt, m, days=None):
    days = days or bt["days"]
    return period_numbers([day_numbers(bt["pf"][m][d], bt["P"]) for d in days], days, bt["P"])


def fc_totals(bt, m, days=None):
    days = sorted(d for d in (days or bt["fc_days"]) if d in bt["fc_days"])
    if not days:
        return None
    real = period_numbers([day_numbers(bt["fc"][m][d]["realised"], bt["P"]) for d in days], days, bt["P"])
    hind = period_numbers([day_numbers(bt["pf"][m][d], bt["P"]) for d in days], days, bt["P"])
    opt = sum(bt["opt"][d]["cashflow_in_period_eur"].sum() for d in days)
    expected = sum(bt["fc"][m][d]["schedule"]["cashflow_in_period_eur"].sum() for d in days)
    errors = np.concatenate([np.abs(bt["fc_days"][d][1].to_numpy() - actual_day(d).to_numpy()) for d in days])
    avg_price = np.concatenate([actual_day(d).to_numpy() for d in days]).mean()
    return {"real": real, "hind": hind, "opt": opt, "expected": expected, "mae": errors.mean(), "avg_price": avg_price,
            "n": len(days)}


# ===================================================================== formatting
def eur(x, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"€{abs(x):,.2f}"
    if x < 0:
        return "−" + s
    return ("+" + s) if sign else s


def num(x, unit="", sign=False, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{abs(x):,.{d}f}{unit}"
    return ("−" + s) if x < 0 else (("+" + s) if sign else s)


def pct(x):
    return "—" if x is None or np.isnan(x) else f"{x:.1%}"


# ===================================================================== CSS
APP_BG = "#E4E4E4"
CARD_BORDER = "#D6D6D6"


def css():
    side_h = "calc(100vh - 30px - 6px)"
    st.html(f"""
<style>
#MainMenu, header[data-testid="stHeader"], footer, [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stSidebarCollapsedControl"] {{display:none !important}}
.stApp {{background:{APP_BG}}}
.block-container, [data-testid="stMainBlockContainer"] {{padding:0 !important; max-width:100% !important}}
html, body, .stApp, .stApp p, .stApp label, .stApp input, .stApp button, .stApp select {{font-family:{FONT} !important; color:{TEXT}}}
.stApp p, .stApp label, .stApp input, .stApp button {{font-size:13px}}
[data-testid="stHorizontalBlock"] {{gap:0 !important}}
[data-testid="stVerticalBlock"] {{gap:0 !important}}
[data-testid="stElementContainer"] {{margin:0}}
.stApp [data-testid="stMarkdownContainer"] p {{margin:0}}

/* ---------- areas (Streamlit sets its own sizes: !important needed) */
.st-key-titlebar {{height:30px !important; background:transparent; justify-content:center !important; padding:0 6px}}
/* three cards on a darker background, 6px apart */
[data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-left) {{gap:6px !important; padding:0 6px}}
.st-key-left, .st-key-right, .st-key-midcard {{border-radius:6px; border:1px solid {CARD_BORDER}; overflow:hidden !important}}
.st-key-midcard {{background:#FFFFFF; height:{side_h} !important; flex:0 0 auto !important; flex-wrap:nowrap !important}}
.st-key-titlebar [data-testid="stHorizontalBlock"] {{align-items:center}}
.st-key-left {{padding-top:8px; height:{side_h} !important; background:{SIDE}; overflow-y:auto !important; flex-wrap:nowrap !important}}
.st-key-right {{padding-top:8px; height:{side_h} !important; background:{SIDE}; overflow-y:auto !important; flex-wrap:nowrap !important}}
.st-key-dayview, .st-key-results {{height:calc(100vh - 30px - 6px - 32px) !important; overflow:hidden !important;
   flex-wrap:nowrap !important}}
.st-key-dayview {{border-right:1px solid {BORDER}}}
.st-key-daybody, .st-key-resultsbody {{flex:0 0 auto !important; overflow:auto !important; flex-wrap:nowrap !important}}
.st-key-daybody, .st-key-resultsbody {{overflow-x:hidden !important; overflow-y:auto !important}}
.st-key-daybody {{height:calc(100vh - 30px - 6px - 32px - 36px) !important}}
.st-key-resultsbody {{height:calc(100vh - 30px - 6px - 32px - 36px) !important}}
.st-key-dayahead .st-key-resultsbody {{height:calc(100vh - 30px - 6px - 32px - 36px) !important}}
.st-key-daybody {{padding:10px 14px 12px}}
.st-key-daybody [data-testid="stElementContainer"]:has(.stPlotlyChart) {{margin-bottom:10px}}

.st-key-titlebar, .st-key-left, .st-key-right, .st-key-dayview, .st-key-results,
.st-key-daynav {{flex:0 0 auto !important}}

.sec {{height:35px; display:flex; align-items:center; padding:0 12px 0 20px; font-size:11px; letter-spacing:.04em; color:{TEXT}}}
.pane-head {{height:35px; display:flex; align-items:center; padding:0 14px; font-size:11px; letter-spacing:.04em;
            border-bottom:1px solid {BORDER}}}
.pane-head .r {{margin-left:auto; font-size:12px; letter-spacing:0; color:{TEXT2}}}
.grp {{display:flex; align-items:center; height:22px; padding:0 8px 0 24px; font-size:11px; font-weight:700;
      border-top:1px solid {BORDER}}}
.grp svg {{margin-right:2px}}
.row {{display:flex; align-items:center; gap:6px; min-height:22px; padding:0 12px 0 24px; font-size:13px}}
.row .r {{margin-left:auto; font-size:12px; color:{TEXT2}}}
.sub {{font-size:12px; color:{TEXT2}}}
.muted {{color:{TEXT2}; font-size:12px}}
.empty {{display:flex; align-items:center; justify-content:center; height:100%; min-height:200px; color:{TEXT2}; font-size:12px}}
.ch-title {{font-size:12px; font-weight:600; padding-top:2px}}
.ch-title span {{font-weight:400; color:{TEXT2}}}
.lg-row {{display:flex; justify-content:flex-end; gap:14px; font-size:12px; min-height:20px; align-items:center;
          padding-right:4px}}
.lg-item {{display:inline-flex; align-items:center; white-space:nowrap}}
.fresh {{font-weight:700; margin-left:6px; font-size:12px}}
.lg-line {{display:inline-block; width:14px; margin-right:5px}}
.lg-box {{display:inline-block; width:10px; height:10px; margin-right:5px}}
.st-key-showmodels {{gap:14px !important; align-items:center; justify-content:flex-end !important; padding-right:12px}}
.st-key-showmodels > div {{width:auto !important; flex:0 0 auto !important}}
.st-key-showmodels [data-testid="stCheckbox"] label {{gap:4px}}

/* ---------- widgets: compact */
.stApp button {{min-height:22px !important; height:22px; padding:0 10px; border-radius:2px; line-height:1}}
.stApp button p {{font-size:12px; line-height:16px}}
.stApp button[kind="primary"] {{background:{BLUE}; border-color:{BLUE}}}
.stApp button[kind="primary"] p {{color:#FFFFFF !important}}
.stApp button[kind="primary"] [data-testid="stIconMaterial"] {{color:#FFFFFF !important}}
.st-key-rename button, .st-key-new_run_side button, .st-key-generate button {{height:24px; min-height:24px !important}}
.st-key-run_name [data-testid="InputInstructions"], .st-key-bess_name [data-testid="InputInstructions"],
[class*="st-key-name_"] [data-testid="InputInstructions"] {{display:none}}
.stApp button[kind="primary"]:disabled {{background:#E5E5E5; border-color:#E5E5E5}}
.stApp button[kind="primary"]:disabled p {{color:{TEXT2} !important}}
.stApp button[kind="secondary"] {{background:#FFFFFF; border:1px solid #CECECE; color:{TEXT}}}
.stApp input {{height:22px !important; min-height:22px !important; padding:0 6px !important; font-size:12px !important}}
.stApp [data-baseweb="input"], .stApp [data-baseweb="base-input"], .stApp [data-baseweb="select"] > div {{
   border-radius:2px !important; min-height:24px !important; height:24px !important; background:#FFFFFF !important}}
.stApp [data-baseweb="input"] {{border:1px solid #CECECE !important}}
.stApp [data-testid="stNumberInputContainer"], .stApp [data-testid="stTextInputRootElement"] {{
   height:24px !important; min-height:24px !important; border:1px solid #CECECE !important; border-radius:2px !important;
   background:#FFFFFF !important}}
.stApp [data-testid="stNumberInputContainer"] input, .stApp [data-testid="stTextInputRootElement"] input {{background:#FFFFFF !important}}
.stApp [data-testid="stDateInputField"] {{min-height:24px !important; height:24px !important; padding:0 4px !important;
   border:1px solid #CECECE !important; border-radius:2px !important; background:#FFFFFF !important; font-size:12px}}
.stApp [data-testid="stDateInputField"] * {{font-size:12px !important}}
.stApp [data-baseweb="select"] * {{font-size:12px !important}}
.stApp [data-testid="stNumberInputStepUp"], .stApp [data-testid="stNumberInputStepDown"] {{display:none}}
.stApp [data-testid="stCheckbox"] label {{min-height:20px; padding:0; gap:5px}}
.stApp [data-testid="stCheckbox"] label p {{font-size:12px}}
.stApp [data-testid="stSlider"] {{padding:0 6px}}
.stApp [data-testid="stSlider"] [data-testid="stSliderThumbValue"], .stApp [data-testid="stSliderTickBarMin"],
.stApp [data-testid="stSliderTickBarMax"] {{display:none}}
.stApp [data-testid="stSlider"] [role="slider"] {{width:14px; height:14px; background:{BLUE}}}
.stApp [data-testid="stSlider"] > div > div > div > div {{height:3px}}

/* mode switch */
.st-key-mode [data-testid="stButtonGroup"] {{background:#EDEDED; padding:2px; border-radius:4px; gap:2px; width:auto}}
.st-key-mode button {{height:20px; min-height:20px; border:1px solid transparent; background:transparent; color:{TEXT2}; padding:0 10px}}
.st-key-mode button[data-selected="true"] {{background:#FFFFFF !important; border-color:#CECECE !important; color:{TEXT} !important}}
.st-key-mode {{padding-left:12px}}
.title {{text-align:center; font-size:12px}}

/* list items (saved runs / schedules): radio styled as a list */
.st-key-runs [role="radiogroup"], .st-key-schedules [role="radiogroup"], .st-key-fetchlist [role="radiogroup"] {{gap:0 !important; width:100%; align-items:stretch !important}}
.st-key-runs [role="radiogroup"] > div, .st-key-schedules [role="radiogroup"] > div {{
   padding:4px 12px 5px 24px; margin:0; width:100%; border:1px solid transparent; cursor:pointer; box-sizing:border-box}}
.st-key-runs [role="radiogroup"] > div[data-selected="true"], .st-key-schedules [role="radiogroup"] > div[data-selected="true"] {{
   background:#E4E6F1; border-color:#0090F1}}
.st-key-runs [data-testid="stRadioOption"] > div > div:first-child,
.st-key-schedules [data-testid="stRadioOption"] > div > div:first-child {{display:none}}
.st-key-runs [data-testid="stRadioOption"], .st-key-schedules [data-testid="stRadioOption"] {{min-height:0; padding:0; margin:0}}
.st-key-runs [data-testid="stRadioOption"] p, .st-key-schedules [data-testid="stRadioOption"] p {{font-weight:600}}
.st-key-runs [data-testid="stRadioCaption"], .st-key-schedules [data-testid="stRadioCaption"] {{padding:0 !important; margin:0 !important}}
.st-key-runs [data-testid="stCaptionContainer"] p, .st-key-schedules [data-testid="stCaptionContainer"] p {{font-size:12px; color:{TEXT2}; font-weight:400; line-height:17px}}
.st-key-schedules [data-testid="stCaptionContainer"] span {{font-size:11px; color:{TEXT}; border-radius:9px; padding:0 6px}}
.st-key-runs, .st-key-schedules {{padding-top:2px}}
.side-title {{font-size:13px; font-weight:600; padding:0 12px 6px 24px}}
.st-key-new_run_top button, .st-key-new_sched_top button {{border:0 !important; background:transparent !important; min-height:22px; height:22px}}
.st-key-new_run_top button:hover, .st-key-new_sched_top button:hover {{background:#E0E0E0 !important}}
[class*="st-key-runitem_"], [class*="st-key-src_"] {{padding:3px 8px 3px 24px; gap:0 !important; flex-wrap:nowrap !important}}
[class*="st-key-runitem_"] {{border:0}}
.ri-name {{font-size:13px; font-weight:600; line-height:18px}}
.ri-sub {{font-size:12px; color:{TEXT2}; line-height:16px; padding-top:2px}}
.ri-unnamed {{color:{TEXT2}; font-weight:400; font-style:italic}}
.chip.ready {{background:#DDF3E8 !important; color:#1E6B45 !important}}
.pulse {{display:inline-block; position:relative; width:7px; height:7px; margin-right:5px; vertical-align:0}}
.pulse::before, .pulse::after {{content:""; position:absolute; inset:0; border-radius:50%; background:{BLUE}}}
.pulse::after {{animation:pulse 1.8s ease-out infinite}}
@keyframes pulse {{0% {{transform:scale(1); opacity:.7}} 100% {{transform:scale(2.6); opacity:0}}}}
@media (prefers-reduced-motion: reduce) {{.pulse::after {{animation:none}}}}
.st-key-settlewait {{height:calc(100vh - 30px - 6px - 32px - 36px) !important; display:flex !important; justify-content:center !important; padding:0 40px; gap:12px !important; flex:0 0 auto !important}}
.chip {{font-size:11px; color:{TEXT}; background:rgba(128,128,145,0.12); border-radius:9px; padding:0 6px}}
[class*="st-key-runitem_"] button, [class*="st-key-src_"] a, [class*="st-key-runitem_"] [data-testid="stPopover"] button {{
   min-height:24px; height:24px; width:24px; padding:0 !important; border:0 !important; background:transparent !important;
   color:{TEXT2}}}
[class*="st-key-runitem_"] button:hover, [class*="st-key-src_"] a:hover {{color:{TEXT}; background:#E0E0E0 !important}}
[data-testid="stPopoverButton"] > div > div[aria-hidden="true"] {{display:none}}
[class*="st-key-runitem_"] {{position:relative; cursor:pointer}}
[class*="st-key-runitem_"]:hover {{background:#E8E8E8}}
[class*="st-key-load_"] {{position:absolute !important; inset:0; z-index:0; width:auto !important}}
[class*="st-key-load_"] button {{width:100% !important; height:100% !important; opacity:0}}
[class*="st-key-runitem_"] > div:not([class*="st-key-load_"]) {{position:relative; z-index:1; pointer-events:none}}
[class*="st-key-runitem_"] [data-testid="stPopover"], [class*="st-key-runitem_"] [class*="st-key-del_"] {{pointer-events:auto !important}}
.st-key-cutoffrow, .st-key-cutoffrow_view {{gap:6px !important; padding:2px 0 4px 20px; flex-wrap:nowrap !important}}
.st-key-cutoff [role="group"] {{min-height:24px !important; height:24px !important}}
.st-key-cutoff input {{font-size:12px !important}}
.st-key-cutoffrow [data-testid="stElementContainer"], .st-key-cutoffrow_view [data-testid="stElementContainer"] {{width:auto !important; flex:0 0 auto !important}}
.st-key-cutoffrow .muted, .st-key-cutoffrow_view .muted {{white-space:nowrap}}
.st-key-cutoffrow .st-key-cutoff, .st-key-cutoffrow_view .st-key-view_cutoff {{width:82px !important; flex:0 0 82px !important}}
.st-key-view_cutoff [role="group"] {{min-height:24px !important; height:24px !important}}
.st-key-view_cutoff input {{font-size:12px !important}}
.st-key-run_name, .st-key-bess_name {{width:calc(100% - 12px) !important}}
.st-key-namerow {{gap:6px !important; flex-wrap:nowrap !important; padding:2px 12px 8px 0}}
.st-key-namerow [class*="st-key-name_"] {{flex:1 1 auto !important; width:auto !important}}
.st-key-runs [data-testid="stElementContainer"], .st-key-schedules [data-testid="stElementContainer"],
.st-key-fetchlist [data-testid="stElementContainer"], .st-key-runs .stRadio, .st-key-schedules .stRadio,
.st-key-fetchlist .stRadio, .st-key-runs .stRadio > div, .st-key-schedules .stRadio > div, .st-key-fetchlist .stRadio > div
{{width:100% !important}}
.st-key-runs [data-testid="stWidgetLabel"], .st-key-schedules [data-testid="stWidgetLabel"] {{display:none}}
.st-key-delete_run {{padding:6px 0 0 24px; align-items:flex-start !important}}
.st-key-delete_run button {{width:auto !important; justify-content:flex-start !important}}
.st-key-delete_run button {{min-height:0; height:20px; padding:0; color:{TEXT2}; font-size:12px; background:transparent}}
.st-key-delete_run button p {{font-size:12px}}
.st-key-delete_run button:hover {{color:#A1260D}}

/* forecast fetch list */
.st-key-fetchlist {{margin:2px 12px 0 24px; width:auto !important; border:1px solid {BORDER}; background:#FFFFFF; max-height:136px; overflow:auto !important; flex-wrap:nowrap !important}}
.st-key-fetchlist [data-testid="stRadio"], .st-key-fetchlist [role="radiogroup"], .st-key-fetchlist [role="radiogroup"] > div {{width:100% !important; box-sizing:border-box}}
.st-key-fetchlist label[data-testid="stRadioOption"] {{width:100%; display:flex}}
.st-key-fetchlist label[data-testid="stRadioOption"] > div {{flex:1; display:flex; align-items:center}}
.st-key-fetchlist label[data-testid="stRadioOption"] [data-testid="stMarkdownContainer"] {{flex:1}}
.st-key-fetchlist [data-testid="stMarkdownContainer"] p {{width:100%}}
.st-key-fetchlist [data-testid="stRadioOption"], .st-key-fetchlist [data-testid="stRadioOption"] > div,
.st-key-fetchlist [data-testid="stMarkdownContainer"] {{width:100%}}
.st-key-fetchlist [role="radiogroup"] > div:first-child {{position:relative}}
.st-key-fetchlist [role="radiogroup"] > div:first-child::after {{content:"latest"; position:absolute; right:2px; top:4px;
   font-size:11px; color:{TEXT2}}}
.st-key-fetchlist [role="radiogroup"] {{gap:0; padding:2px 6px}}
.st-key-fetchlist label {{min-height:22px; margin:0}}
.st-key-fetchlist label p {{font-size:12px}}

/* result-type tabs */
.st-key-periodfields {{padding-right:12px}}
.st-key-viewbar {{height:32px !important; flex:0 0 auto !important; padding:0 14px; gap:8px !important;
   border-bottom:1px solid {BORDER}; flex-wrap:nowrap !important}}
.st-key-viewbar > div {{width:auto !important; flex:0 0 auto}}
.st-key-viewbar [data-testid="stElementContainer"]:has(.vb-right) {{margin-left:auto}}
.vb-day {{font-size:12px; display:flex; align-items:center; gap:8px}}
.st-key-download button {{border:1px solid #CECECE !important; background:#FFFFFF !important}}
.st-key-dayahead .st-key-resultsbody {{padding-top:10px !important}}
.st-key-dayahead .st-key-resultsbody [data-testid="stElementContainer"]:has(.stPlotlyChart) {{margin-bottom:10px}}
.st-key-dayview .st-key-daybody .res-wrap {{padding:0 0 12px}}
.st-key-midcard:has(.st-key-dayahead) table.res td:first-child {{white-space:nowrap}}
.tiles.da {{padding:0 0 10px}}
.st-key-dayahead .tiles.da {{padding:0 14px 10px}}
.tiles.da {{flex-direction:column}}
.tiles.da .tile {{flex:none; box-sizing:border-box; height:84px}}
.tiles.da .tile:first-child {{height:124px}}
.wf-row {{display:flex; align-items:center; gap:6px; height:24px; font-size:11px}}
.wf-row.two {{height:24px}}
.wf-l {{width:66px; color:{TEXT2}; white-space:nowrap}}
.wf-track {{position:relative; flex:1; height:10px}}
.wf-track.two {{height:18px}}
.wf-bar {{position:absolute; top:0; height:10px; border-radius:1px}}
.wf-track.two .wf-bar {{height:8px}}
.wf-track.two .wf-bar + .wf-bar {{top:10px}}
.wf-v {{width:48px; text-align:right; white-space:nowrap}}
.wf-row.two .wf-v {{display:flex; flex-direction:column; font-size:10px; line-height:11px}}
.wf-vp {{color:{TEXT2}}}
.wf-v.b {{font-weight:600}}
.wf-key {{font-size:10px; color:{TEXT2}}}
.wf-key i {{display:inline-block; width:8px; height:8px; border-radius:1px; margin:0 3px 0 8px; vertical-align:-1px}}
.wf-tl {{display:flex; justify-content:space-between}}
.ps-row {{display:flex; align-items:center; gap:6px; height:18px; font-size:11px}}
.ps-row.head {{height:10px; font-size:10px; color:{TEXT2}}}
.ps-name {{width:66px; color:{TEXT2}}}
.ps-axis, .ps {{flex:1}}
.ps {{position:relative; height:12px; margin:0 6px}}
.ps-track {{position:absolute; top:3px; height:6px; background:#E2E0EE; border-radius:3px}}
.ps-mark {{position:absolute; top:0; width:12px; height:12px; border-radius:50%; margin-left:-6px; border:2px solid #FFFFFF; box-sizing:border-box}}
.ps-mark.sell {{border-radius:2px}}
.ps-v {{width:42px; text-align:right; white-space:nowrap}}
.ps-foot {{font-size:10px; color:{TEXT2}; margin-top:3px}}
.ps-foot b {{color:{TEXT}}}
.countdown {{text-align:center}}
.cd-lbl {{font-size:11px; color:{TEXT2}; text-transform:uppercase; letter-spacing:.04em}}
.cd-big {{font-size:26px; font-weight:600; color:{TEXT}; margin:4px 0 8px}}
.cd-bar {{position:relative; width:180px; height:3px; margin:0 auto 10px; background:#E4E6F1; border-radius:2px; overflow:hidden}}
.cd-bar i {{position:absolute; top:0; left:-40%; width:40%; height:100%; background:{BLUE}; border-radius:2px;
  animation:cdbar 1.8s ease-in-out infinite}}
@keyframes cdbar {{0% {{left:-40%}} 100% {{left:100%}}}}
@media (prefers-reduced-motion: reduce) {{.cd-bar i {{animation:none; left:30%}}}}
.ch-title .live-note {{color:{BLUE}; font-weight:400; margin-left:10px; font-size:11px}}
.fetchnote {{height:40px; display:flex; align-items:center; padding-left:30px; font-size:12px; color:{TEXT2}}}
.st-key-fetchrow {{height:40px !important; padding:0 8px 0 34px; gap:12px !important; flex-wrap:nowrap !important}}
.st-key-fetchrow > div:has([data-testid="stSlider"]) {{flex:1 1 auto !important}}
.st-key-fetchrow [data-testid="stSlider"] [data-testid="stSliderThumbValue"] {{display:block !important; font-size:11px; color:{TEXT2}}}
.st-key-fetchrow [data-testid="stSliderTickBar"] {{display:none !important}}
.st-key-fetchrow [data-testid="stCheckbox"] p, .st-key-fetchrow label p {{font-size:12px; white-space:nowrap}}
.vb-label {{font-size:11px; letter-spacing:.04em; color:{TEXT2}; text-transform:uppercase}}
.st-key-result_tab [data-testid="stButtonGroup"] {{background:#EDEDED; padding:2px; border-radius:4px; gap:2px; width:auto}}
.st-key-result_tab button {{height:22px; min-height:22px; border:1px solid transparent; background:transparent; color:{TEXT2}; padding:0 10px}}
.st-key-result_tab button[data-selected="true"] {{background:#FFFFFF !important; border-color:#CECECE !important; color:{TEXT} !important}}
.st-key-show_models [data-testid="stButtonGroup"] {{gap:6px; flex-wrap:nowrap}}
.st-key-show_models button {{height:22px; min-height:22px; padding:0 10px; border-radius:11px; background:#FFFFFF}}
.st-key-show_models button p {{font-size:12px}}
.st-key-show_models button:nth-of-type(1) {{border:1px solid {INDIGO}}}
.st-key-show_models button:nth-of-type(2) {{border:1px solid {YELLOW}}}
.st-key-show_models button:nth-of-type(1)[data-selected="true"] {{background:{INDIGO}}}
.st-key-show_models button:nth-of-type(2)[data-selected="true"] {{background:{YELLOW}}}
.st-key-show_models button[data-selected="true"] p {{color:#FFFFFF !important}}
.st-key-show_models button:nth-of-type(2)[data-selected="true"] p {{color:{TEXT} !important}}

/* day nav */
.st-key-daynav {{height:35px; border-bottom:1px solid {BORDER}; padding:0 8px 0 14px}}
.st-key-daynav [data-testid="stHorizontalBlock"] {{align-items:center; height:35px}}
.st-key-daynav button, .st-key-calhead button {{border:0 !important; background:transparent !important; padding:0 4px}}

/* results table */
table.res {{width:100%; border-collapse:collapse; font-size:12px}}
table.res th {{text-align:right; font-weight:600; padding:0 8px 0 8px; height:24px; background:#E4E4E4; border-bottom:1px solid #D4D4D4}}
table.res th:first-child {{text-align:left}}
table.res td {{text-align:right; padding:0 8px 0 8px; height:20px; border-bottom:1px solid #F0F0F0; white-space:nowrap}}
table.res td:first-child {{text-align:left; white-space:normal}}
table.res tr.h td {{font-weight:700; font-size:11px; height:22px; padding:0 8px; background:#F3F3F3; border-top:8px solid #FFFFFF; border-bottom:1px solid #E8E8E8; letter-spacing:.02em}}
table.res td .s {{display:block; font-size:11px; color:{TEXT2}}}
.res-wrap {{padding:0 14px 12px}}
table.res tr.total td {{font-weight:600}}
.tip {{cursor:help}}
table.res tr.sub td:first-child {{padding-left:14px; color:{TEXT2}}}
table.res tr.sub td {{color:{TEXT2}}}

/* headline tiles above the results */
.tiles {{display:flex; flex-wrap:wrap; gap:8px; padding:10px 14px 4px}}
.tile.share {{min-width:150px}}
.st-key-daybody .tiles {{padding:0 0 4px}}
.st-key-daybody .tiles.da {{padding:0 0 10px}}
.tile {{flex:1; border:1px solid {BORDER}; padding:6px 10px 7px; background:#FFFFFF}}
.tile .tl {{font-size:11px; color:{TEXT2}; margin-bottom:3px}}
.tile .tr {{display:flex; align-items:center; font-size:12px; line-height:20px}}
.tile .tr b {{margin-left:auto; font-size:15px; font-weight:600}}
.tile .sw {{display:inline-block; width:8px; height:8px; margin-right:6px}}
.tile .big {{font-size:20px; font-weight:600; line-height:24px}}
.tile .tsub {{font-size:12px; color:{TEXT2}}}
.tile .bars {{display:flex; justify-content:center; align-items:flex-end; gap:18px; height:76px}}
.tile .bcol {{display:flex; flex-direction:column; align-items:center; justify-content:flex-end; height:100%}}
.tile .bval {{font-size:12px; font-weight:600; line-height:16px; margin-bottom:2px}}
.tile .bar {{width:26px; border-radius:2px 2px 0 0}}
.tile .bname {{font-size:11px; color:{TEXT2}; line-height:14px; padding-top:2px; border-top:1px solid #CECECE;
               width:44px; text-align:center}}
.tile .piebox {{display:flex; align-items:center; gap:8px; height:76px}}
.tile .pie {{width:50px; height:50px; border-radius:50%; flex:0 0 auto}}
.tile.wide {{flex:2}}
.tile .lgrow {{font-size:11px; color:{TEXT2}; text-align:center; padding-top:4px}}
.tile .lgrow .sw {{width:8px; height:8px; margin-right:4px}}
.tile .bgroups {{display:flex; justify-content:space-around; align-items:flex-end; width:100%}}
.tile .bgroup {{display:flex; flex-direction:column; align-items:center}}
.tile .bpair {{display:flex; gap:4px; align-items:flex-end; height:64px; border-bottom:1px solid #CECECE; padding:0 4px}}
.tile .bpair .bcol {{height:100%}}
.tile .bpair .bval {{font-size:11px}}
.tile .gname {{font-size:11px; line-height:14px; padding-top:2px}}
.tile .sbar {{width:30px; height:64px; display:flex; flex-direction:column; justify-content:flex-end;
              border-bottom:1px solid #CECECE}}
.tile .glost {{font-size:11px; line-height:14px; color:{TEXT2}}}
.tile .vo {{display:flex; align-items:flex-end; gap:16px; padding-top:4px}}
.tile .vo-bars {{display:flex; gap:10px; align-items:flex-end}}
.tile .vo-key {{border-collapse:collapse; font-size:11px; color:{TEXT2}; margin-bottom:16px}}
.tile .vo-key td {{padding:1px 0; line-height:16px; white-space:nowrap}}
.tile .vo-key .vo-m {{text-align:right; padding-left:14px}}
.tile .vo-key .vo-v {{text-align:right; padding-left:14px; color:{TEXT}}}
.tile .vo-key .vo-real td {{color:{TEXT}; font-weight:600}}
.tile .vo-key .sw {{margin-right:5px}}
.tile .pierow {{display:flex; align-items:center; gap:8px; height:34px; font-size:12px}}
.tile .pierow b {{margin-left:auto; font-size:15px; font-weight:600}}
.tile .pie.sm {{width:28px; height:28px}}
.tile .piebox .tsub {{font-size:11px; white-space:nowrap; line-height:14px}}
.tile .piebox .big {{font-size:18px}}

.note {{font-size:12px; color:{TEXT2}; padding:6px 0 0}}

/* parameters */
.st-key-params [data-testid="stHorizontalBlock"] {{align-items:center; padding:0 8px 0 24px; min-height:28px; height:28px !important}}
.st-key-params [data-testid="stSlider"] {{height:28px !important; display:flex; flex-direction:column; justify-content:center}}
.st-key-params [data-testid="stSlider"] > div {{margin-top:0 !important; padding-top:0 !important}}
.st-key-params .stElementContainer:has([data-testid="stSlider"]) {{height:28px !important}}
.plabel {{font-size:12px}}
.punit {{font-size:12px; color:{TEXT2}; padding-left:6px; white-space:nowrap}}

/* calendar */
.st-key-calendar {{padding:0 12px 4px 24px}}
.st-key-calendar [data-testid="stHorizontalBlock"] {{align-items:center}}
.st-key-calendar button {{height:21px; min-height:21px; width:100%; border:0 !important; background:transparent !important; padding:0; border-radius:0}}
.st-key-calendar button:hover {{background:#E8E8E8 !important}}
.st-key-calendar button:disabled {{background:transparent !important}}
.st-key-calendar button:disabled p {{color:#C8C8C8 !important}}
.st-key-calendar button p {{font-size:11px}}
.calhd {{text-align:center; font-size:10px; color:{TEXT2}; height:18px}}
.calmonth {{text-align:center; font-size:11px}}

</style>""")


def group(title, first=False, right=""):
    border = "border-top:0;" if first else ""
    st.html(f'<div class="grp" style="{border}"><span>{title}</span>'
            f'<span style="margin-left:auto">{right}</span></div>')


def swatch_css():
    """Colour swatch before each model checkbox label (legend toggles and model list)."""
    rules = []
    for m, spec in MODELS.items():
        rules.append(f'.st-key-run_model_{m} label p::before, [class*="st-key-view_model_{m}_"] label p::before '
                     f'{{content:""; display:inline-block; width:10px; height:10px; background:{spec["colour"]};'
                     f' margin-right:5px; vertical-align:middle}}')
    st.html("<style>" + "\n".join(rules) + "</style>")


# ===================================================================== charts
def base_fig(height, x0, x1):
    fig = go.Figure()
    fig.update_layout(
        height=height, margin=dict(l=36, r=6, t=4, b=20), paper_bgcolor="#FFFFFF", plot_bgcolor=PLOT_BG,
        font=dict(family="Segoe UI, sans-serif", size=11, color=TEXT2), showlegend=False,
        hovermode="x unified", hoverlabel=dict(font_size=11, bgcolor="#FFFFFF", bordercolor=BORDER),
    )
    fig.update_xaxes(range=[x0, x1], showgrid=False, showline=True, linecolor="#CECECE", tickformat="%H",
                     dtick=3 * 3600 * 1000, fixedrange=True, ticks="", hoverformat="%H:%M")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True, ticks="", showline=False)
    return fig


LINE_W = 1.5          # model lines
DASH = "3px,2px"      # short dashes (forecast / perfect foresight)


def add_price_bg(fig, x, prices):
    """Background price on the hidden first y-axis; the model lines then go on the second axis (yaxis2),
    because Plotly draws the second axis on top of the first - this keeps the price at the back."""
    fig.add_trace(go.Scatter(x=x, y=prices, yaxis="y", line=dict(color=PRICE_BG, width=1, shape="hv"),
                             hoverinfo="skip"))
    fig.update_layout(yaxis=dict(visible=False, showgrid=False),
                      yaxis2=dict(overlaying="y", side="left", tickmode="auto", nticks=5, gridcolor=GRID, zeroline=False, fixedrange=True,
                                  ticks="", showline=False))


def xs(index):
    return index.tz_localize(None)


def day_range(day):
    x0 = pd.Timestamp(day)
    return x0, x0 + pd.Timedelta(hours=24)


def show_fig(fig, key):
    st.plotly_chart(fig, key=key, config={"displayModeBar": False}, width="stretch")


def legend_html(items):
    """One legend row, right-aligned. items: (label, colour, style) with style "line", "light" (faded line),
    "dash" or "box"."""
    parts = []
    for label, colour, style in items:
        if style == "box":
            mark = f'<span class="lg-box" style="background:{colour}"></span>'
        else:
            border = "dashed" if style == "dash" else "solid"
            op = "opacity:.45;" if style == "light" else ""
            mark = "".join(f'<span class="lg-line" style="border-top:2px {border} {c};{op}"></span>'
                           for c in (colour if isinstance(colour, list) else [colour]))
        parts.append(f'<span class="lg-item">{mark}{label}</span>')
    return f'<div class="lg-row">{"".join(parts)}</div>'


def chart_header(title, legend=None, note=""):
    """Every chart: the title (with an optional grey note), then one legend row explaining what is drawn."""
    n = f' <span>· {note}</span>' if note else ""
    st.html(f'<div class="ch-title">{title}{n}</div>' + (legend_html(legend) if legend else
                                                          '<div class="lg-row"></div>'))


def model_items(models, price=False):
    items = [(model_label(m), MODELS[m]["colour"], "line") for m in visible(models)]
    return items + ([("Price", PRICE_BG, "line")] if price else [])


def visible(models):
    if ss.get("mode") == "Day ahead":  # one model there, no show/hide
        return models
    return [m for m in models if m in (ss.get("show_models") or [])]


def price_chart(day, series, title, key, legend=None):
    """series: list of (Series, colour, dash, name). legend: (label, colour, style) items, None for one series."""
    chart_header(title, legend)
    fig = base_fig(150, *day_range(day))
    for s, colour, dash, name in series:
        fig.add_trace(go.Scatter(x=xs(s.index), y=s.to_numpy(), name=name,
                                 line=dict(color=colour, width=1.25, dash=DASH if dash == "dash" else dash,
                                           shape="hv"),
                                 hovertemplate="€%{y:.2f}"))
    show_fig(fig, key)


HATCH = "repeating-linear-gradient(45deg, #BDBDBD 0 2px, #EEEEEE 2px 5px)"  # "lost to model" segments
BELOW_ZERO = "#E1DFF0"


def shade_below_zero(fig, arrays, yref="y", subplots=False):
    """Cashflow charts: grey background below €0, white above, so a dip below zero is obvious."""
    vals = np.concatenate([np.asarray(a, dtype=float) for a in arrays]) if arrays else np.array([0.0])
    lo, hi = min(0.0, np.nanmin(vals)), max(0.0, np.nanmax(vals))
    pad = (hi - lo) * 0.08 or 1.0
    lo, hi = lo - pad, hi + pad
    if subplots:
        fig.update_yaxes(range=[lo, hi])
        fig.add_hrect(y0=lo, y1=0, fillcolor=BELOW_ZERO, line_width=0, layer="below", row="all", col="all")
    else:
        fig.update_layout({("yaxis" if yref == "y" else "yaxis2") + "_range": [lo, hi]})
        fig.add_shape(type="rect", xref="paper", x0=0, x1=1, yref=yref, y0=lo, y1=0, fillcolor=BELOW_ZERO,
                      line_width=0, layer="below")


def model_chart(day, models, lines, title, note, key, y_range=None, zero=False, prices=None):
    """lines: list of (model, Series, dash). Models switched off in the title bar are not drawn."""
    chart_header(title, model_items(models, price=prices is not None), note)
    fig = base_fig(150, *day_range(day))
    ax = "yaxis"
    if prices is not None:
        add_price_bg(fig, xs(prices.index), prices.to_numpy())
        ax = "yaxis2"  # model lines on top of the price
    shown = visible(models)
    is_eur = "€" in title
    drawn = [(m, s, dash) for m, s, dash in lines if m in shown]
    if zero:
        shade_below_zero(fig, [s.to_numpy() for _, s, _ in drawn], yref="y2" if ax == "yaxis2" else "y")
    for m, s, dash in drawn:
        fig.add_trace(go.Scatter(x=xs(s.index), y=s.to_numpy(), name=MODELS[m]["name"],
                                 yaxis="y2" if ax == "yaxis2" else "y",
                                 line=dict(color=MODELS[m]["colour"], width=LINE_W,
                                           dash=DASH if dash == "dash" else dash, shape="hv"),
                                 hovertemplate=("€%{y:,.2f}" if is_eur else "%{y:.2f} MWh")))
    if y_range:
        fig.update_layout({f"{ax}_range": y_range})  # only the visible axis, not the background-price axis
    if is_eur:
        fig.update_layout({f"{ax}_tickprefix": "€", f"{ax}_tickformat": ",.0f"})
    show_fig(fig, key)


def split_chart(pf, real, models, key, x_range, hourly=True, height=150):
    """One small chart per model, same € scale. In each: realised as a full-colour line with the area under it
    shaded (the realised cashflow), perfect foresight as a light line of the same colour.
    pf, real: {model: cumulative Series}."""
    from plotly.subplots import make_subplots
    shown = [m for m in models if m in visible(models)]
    if not shown:
        st.html(f'<div class="empty" style="height:{height}px;min-height:{height}px">No model selected</div>')
        return
    fig = make_subplots(rows=1, cols=len(shown), shared_yaxes=True, horizontal_spacing=0.05,
                        subplot_titles=[model_label(m) for m in shown])
    one_point = len(next(iter(real.values()))) == 1
    mode = "lines+markers" if one_point else "lines"
    shape = "hv" if hourly else "linear"
    for c, m in enumerate(shown, start=1):
        col = MODELS[m]["colour"]
        x = xs(real[m].index) if hourly else real[m].index
        fig.add_trace(go.Scatter(x=x, y=real[m].to_numpy(), name="At clearing prices", mode=mode, line=dict(color=col, width=LINE_W, shape=shape),
                                 hovertemplate="€%{y:,.0f}"), row=1, col=c)
        fig.add_trace(go.Scatter(x=x, y=pf[m].to_numpy(), name="Perfect foresight", mode=mode,
                                 line=dict(color=col + "70", width=LINE_W, shape=shape),
                                 hovertemplate="€%{y:,.0f}"), row=1, col=c)
    shade_below_zero(fig, [real[m].to_numpy() for m in shown] + [pf[m].to_numpy() for m in shown], subplots=True)
    fig.update_layout(
        height=height, margin=dict(l=44, r=6, t=18, b=20), paper_bgcolor="#FFFFFF", plot_bgcolor=PLOT_BG,
        font=dict(family="Segoe UI, sans-serif", size=11, color=TEXT2), showlegend=False,
        hovermode="x unified", hoverlabel=dict(font_size=11, bgcolor="#FFFFFF", bordercolor=BORDER))
    fig.update_annotations(font=dict(size=11, color=TEXT), yshift=-2)
    if hourly:
        fig.update_xaxes(range=list(x_range), showgrid=False, showline=True, linecolor="#CECECE", tickformat="%H",
                         tickvals=[x_range[0] + pd.Timedelta(hours=h) for h in (0, 6, 12, 18)],  # no 24:00 tick
                         fixedrange=True, ticks="", hoverformat="%H:%M")
    else:
        fig.update_xaxes(range=list(x_range), showgrid=False, showline=True, linecolor="#CECECE",
                         tickformat="%d %b", hoverformat="%a %d.%m.%Y", fixedrange=True, nticks=4)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True, ticks="", showline=False,
                     tickprefix="€", tickformat=",.0f", nticks=5)
    show_fig(fig, key)


def split_key(models):
    """Legend of the realised / perfect foresight panels, in the colours of the models shown."""
    cols = [MODELS[m]["colour"] for m in visible(models)]
    return [("At clearing prices", cols, "line"), ("Perfect foresight", cols, "light")]


def empty_chart(title, text):
    chart_header(title)
    st.html(f'<div class="empty" style="height:150px;min-height:150px">{text}</div>')


def soc_range(v):
    return [0, max(v["capacity"], v["soc_max"]) * 1.02]


# ===================================================================== list items
def dmy(iso):
    """'2026-12-07' -> '07.12.2026' (the one date format shown in the app)."""
    return f"{date.fromisoformat(iso):%d.%m.%Y}"


def run_title(run):
    return dmy(run["from"]) if run["from"] == run["to"] else f"{dmy(run['from'])} – {dmy(run['to'])}"


# ===================================================================== layout: title bar
css()
swatch_css()

with st.container(key="titlebar"):
    c1, c2 = st.columns([1, 3], vertical_alignment="center")
    with c1:
        st.segmented_control("Mode", ["Backtest", "Day ahead"], default="Backtest", key="mode",
                             label_visibility="collapsed")
    mode = ss.get("mode") or "Backtest"


def keep_view():
    """Clicking the selected view again would deselect it: keep the last choice instead."""
    if ss.result_tab is None:
        ss.result_tab = ss.get("view_prev", "Perfect foresight")
    ss.view_prev = ss.result_tab


def empty_card(text):
    """Nothing to show in the middle card: one message, centred in the whole card."""
    st.html(f'<div class="empty" style="height:calc(100vh - 30px - 6px - 2px)">{text}</div>')


def view_bar(run=None, backtest=True):
    """Slim bar above the day view and results: what those two panes show."""
    with st.container(key="viewbar", horizontal=True, vertical_alignment="center"):
        if backtest:
            has_fc = bool(run and run.get("use_forecast"))
            if not has_fc:
                ss.result_tab = "Perfect foresight"
            st.html('<div class="vb-label">View</div>')
            st.segmented_control("View", ["Perfect foresight", "Forecast days"], key="result_tab",
                                 label_visibility="collapsed", disabled=not has_fc, on_change=keep_view)
        st.html('<div class="vb-label vb-right">Show</div>')
        options = [m for m in MODELS if m in run["models"]] if run else list(MODELS)
        ss.show_models = [m for m in options if m not in ss.get("show_off", [])]
        st.pills("Show", options, selection_mode="multi", key="show_models", label_visibility="collapsed",
                 on_change=lambda: ss.update(show_off=[m for m in MODELS if m not in ss.show_models
                                                       and m in options]))

col_left, col_mid, col_right = st.columns([248, 912, 280])

# ===================================================================== shared: data last fetched
def fresh_mark(t):
    """Green check if the data is from the last hour, red cross if older (time to refresh)."""
    fresh = t is not None and pd.Timestamp.now(tz=TIMEZONE) - pd.Timestamp(t).tz_convert(TIMEZONE) <= pd.Timedelta(hours=1)
    return (f'<span class="fresh" style="color:{"#2E7D32" if fresh else "#C62828"}" '
            f'title="{"Updated within the last hour" if fresh else "Older than 1 hour: refresh"}">'
            f'{"✓" if fresh else "✕"}</span>')


def data_last_fetched():
    gl, gr = st.columns([5, 1], vertical_alignment="center")
    with gl:
        st.html('<div class="grp" style="border-top:0"><span>DATA</span></div>')
    with gr:
        if st.button("", icon=":material/refresh:", key="refresh", help="Fetch new data now"):
            refresh_prices.clear()
            refresh_forecasts.clear()
            ss.refresh_token += 1
            ss.pop("startup_logged", None)
            st.rerun()
    fc_txt = f"Latest forecast {fc_last:%d.%m.%Y %H:%M}" if fc_last is not None else "No forecasts yet"
    forecast_watch()
    sources = [("ENTSO-E day-ahead prices", f"Last fetched {fetched_time:%d.%m.%Y %H:%M}", ENTSOE_URL, "entsoe",
                fetched_time),
               (FORECAST_SOURCE, fc_txt, EMAPS_URL, "emaps", fc_last)]
    for name, sub, url, k, t in sources:
        with st.container(key=f"src_{k}", horizontal=True, vertical_alignment="center"):
            st.html(f'<div class="ri-name" style="font-weight:400">{name}{fresh_mark(t)}</div><div class="ri-sub">{sub}</div>',
                    width="stretch")
            st.link_button("", url, icon=":material/open_in_new:", type="tertiary", help=f"Open {url}")
    st.html('<div style="height:6px"></div>')


# ===================================================================== shared: parameters
def sync_param(src, dst):
    """Slider and number field of one parameter show the same value."""
    ss[dst] = ss[src]


def parameters_panel(view=None):
    """view: a saved run's parameters, shown read-only. None: the editable fields for a new run."""
    group("PARAMETERS")
    if view is not None:
        with st.container(key="params"):
            for key, label, unit, lo, hi, step, default, fmt in PARAM_SPECS:
                v = dod_of(view) if key == "dod" else view[key]
                c1, c2, c3, c4 = st.columns([0.9, 1.15, 0.55, 0.62], vertical_alignment="center")
                c1.html(f'<div class="plabel">{label}</div>')
                if hi is not None:
                    c2.slider(label, float(lo), float(hi), float(v), disabled=True, label_visibility="collapsed",
                              key=f"view_{key}_s")
                c3.number_input(label, value=float(v), format="%g", disabled=True, label_visibility="collapsed",
                                key=f"view_{key}_n")
                c4.html(f'<div class="punit">{unit}</div>')
                if key == "dod":
                    soc_rows(view, "view")
        return
    cap = float(ss["p_capacity_n"])
    with st.container(key="params"):
        for key, label, unit, lo, hi, step, default, fmt in PARAM_SPECS:
            hi = cap if hi == "cap" else hi
            if hi is not None:  # keep the value inside the range (e.g. capacity was lowered)
                for k in (f"p_{key}_n", f"p_{key}_s"):
                    ss[k] = type(ss[k])(min(max(ss[k], lo), hi))
            c1, c2, c3, c4 = st.columns([0.9, 1.15, 0.55, 0.62], vertical_alignment="center")
            c1.html(f'<div class="plabel">{label}</div>')
            if hi is not None:
                c2.slider(label, lo, hi, step=step, key=f"p_{key}_s", label_visibility="collapsed",
                          on_change=sync_param, args=(f"p_{key}_s", f"p_{key}_n"))
            c3.number_input(label, lo, hi, step=step, format=fmt, key=f"p_{key}_n", label_visibility="collapsed",
                            on_change=sync_param, args=(f"p_{key}_n", f"p_{key}_s"))
            c4.html(f'<div class="punit">{unit}</div>')
            if key == "dod":
                soc_rows(current_params(), "auto")


def soc_rows(v, prefix):
    """SoC min / max / start, set by the depth of discharge: read-only."""
    cap = v["capacity"]
    for key, label, unit in SOC_FROM_DOD:
        ss[f"{prefix}_{key}_s"] = ss[f"{prefix}_{key}_n"] = float(v[key])
        c1, c2, c3, c4 = st.columns([0.9, 1.15, 0.55, 0.62], vertical_alignment="center")
        c1.html(f'<div class="plabel tip" title="Set by the depth of discharge">{label}</div>')
        c2.slider(label, 0.0, float(max(cap, v[key])), disabled=True, label_visibility="collapsed",
                  key=f"{prefix}_{key}_s")
        c3.number_input(label, format="%g", disabled=True, label_visibility="collapsed", key=f"{prefix}_{key}_n")
        c4.html(f'<div class="punit">{unit}</div>')


# =====================================================================================================
#                                              BACKTEST
# =====================================================================================================
def default_period():
    return LAST_DATA_DAY if LAST_DATA_DAY <= TODAY.date() else TODAY.date()


def next_run_id(runs):
    return (max([r["id"] for r in runs]) + 1) if runs else 1


def run_name(run):
    return run.get("name") or f"Run {run['id']}"


def make_run(d_from, d_to, name=""):
    runs = read_json(RUNS_PATH)
    v = current_params()
    rid = next_run_id(runs)
    spec = {"id": rid, "name": name.strip() or f"Run {rid}",
            "saved_at": pd.Timestamp.now(tz=TIMEZONE).strftime("%d.%m.%Y %H:%M"),
            "from": str(d_from), "to": str(d_to), "params": v,
            "models": [m for m in MODELS if ss[f"run_model_{m}"]],
            "use_forecast": ss.use_forecast, "cutoff": ss.cutoff}
    bt = compute_backtest(spec)
    spec["nets"] = {m: float(pf_totals(bt, m)["net"]) for m in spec["models"]} if bt["days"] else {}
    runs.append(spec)
    write_json(RUNS_PATH, runs)
    n = len(bt["days"])
    log(f"Backtest {spec['from']} → {spec['to']} ({n} day{'s' if n != 1 else ''})")
    log(f"Battery: {v['power']:g} MW / {v['capacity']:g} MWh, efficiency {v['efficiency']:g}%, "
        f"SoC {v['soc_min']:g}–{v['soc_max']:g} MWh, start {v['soc_start']:g} MWh")
    for m in spec["models"]:
        log(f"Running {'LP optimisation' if m == 'LP' else 'greedy heuristic'}... done")
    if spec["use_forecast"]:
        log(f"Forecast days (latest forecast before {spec['cutoff']} day before): {len(bt['fc_days'])} of {n}")
    for m in spec["models"]:
        log(f"{MODELS[m]['name'].split()[0] + ' profit:':<15}{eur(spec['nets'].get(m, np.nan))}")
    ss.selected_run = spec["id"]
    ss.day_view_day = bt["days"][0] if bt["days"] else None
    return spec


def generate_run():
    d0, d1 = sorted([ss.cal_from, ss.cal_to or ss.cal_from])
    make_run(d0, d1, ss.get("run_name", ""))
    ss.run_name = ""
    ss.run_draft = False  # the run being set up is now a generated run


def load_run(rid):
    ss.selected_run = rid


def open_draft():
    """Open the new-run form. If a run is being set up, it comes back exactly as it was left."""
    ss.run_draft = True
    ss.selected_run = None


def discard_draft_run():
    """Throw away the run being set up and go back to the newest generated run."""
    ss.run_draft = False
    ss.run_name = ""
    runs = read_json(RUNS_PATH)
    ss.selected_run = runs[-1]["id"] if runs else None


def new_run():
    """Open the new-run form, pre-filled with the viewed run's settings (replaces the run being set up)."""
    runs = {r["id"]: r for r in read_json(RUNS_PATH)}
    run = runs.get(ss.get("selected_run"))
    if run:
        for key, *_ in PARAM_SPECS:
            value = dod_of(run["params"]) if key == "dod" else run["params"][key]
            ss[f"p_{key}_n"] = ss[f"p_{key}_s"] = type(ss[f"p_{key}_n"])(value)
        for m in MODELS:
            ss[f"run_model_{m}"] = m in run["models"]
        ss.use_forecast = bool(run.get("use_forecast"))
        ss.cutoff = run.get("cutoff", ss.cutoff)
        ss.cal_from, ss.cal_to = date.fromisoformat(run["from"]), date.fromisoformat(run["to"])
        ss.period_range = (ss.cal_from, ss.cal_to)
    ss.run_name = ""
    ss.selected_run = None
    ss.run_draft = True


def rename_run(rid):
    name = ss[f"name_{rid}"].strip()
    if not name:
        return
    runs = read_json(RUNS_PATH)
    for r in runs:
        if r["id"] == rid:
            r["name"] = name
    write_json(RUNS_PATH, runs)


def delete_run(rid):
    write_json(RUNS_PATH, [r for r in read_json(RUNS_PATH) if r["id"] != rid])
    if ss.get("selected_run") == rid:
        ss.selected_run = None


def saved_label(run):
    """'Saved on 08.12.2026, 00:31' (runs saved before the time was recorded: just 'Saved')."""
    if not run.get("saved_at"):
        return "Saved"
    day, _, time = run["saved_at"].partition(" ")
    return f"Saved on {day}, {time}"


def saved_runs_list(runs):
    """One row per run: name and a status chip; click the row to open it, bin to delete. The open run is highlighted.
    The run being set up (if any) is shown on top as "Not saved"."""
    sel = "new" if ss.selected_run is None else ss.selected_run
    st.html(f"<style>.st-key-runitem_{sel} {{background:#E4E6F1; outline:1px solid #0090F1;"
            f" outline-offset:-1px}}</style>")
    if ss.get("run_draft"):
        name = ss.get("run_name", "").strip()
        with st.container(key="runitem_new", horizontal=True, vertical_alignment="center"):
            st.button("load", key="load_new", on_click=open_draft)  # covers the row (CSS)
            st.html(f'<div class="ri-name{"" if name else " ri-unnamed"}">{html.escape(name or "Unnamed")}</div>'
                    '<div class="ri-sub"><span class="chip">Not saved</span></div>', width="stretch")
            st.button("", icon=":material/close:", key="del_new", type="tertiary", help="Discard",
                      on_click=discard_draft_run)
    for r in reversed(runs):
        rid = r["id"]
        with st.container(key=f"runitem_{rid}", horizontal=True, vertical_alignment="center"):
            st.button("load", key=f"load_{rid}", on_click=load_run, args=(rid,))  # covers the row (CSS)
            st.html(f'<div class="ri-name">{html.escape(run_name(r))}</div>'
                    f'<div class="ri-sub"><span class="chip">{saved_label(r)}</span></div>',
                    width="stretch")
            st.button("", icon=":material/close:", key=f"del_{rid}", type="tertiary", help="Delete",
                      on_click=delete_run, args=(rid,))


def backtest():
    runs = read_json(RUNS_PATH)
    run = next((r for r in runs if r["id"] == ss.get("selected_run")), None)
    if run is None:
        ss.selected_run = None
        ss.run_draft = True
    else:
        bt = compute_backtest(run)
        days = bt["days"]
        models = run["models"]
        if ss.get("day_view_day") not in days and days:
            ss.day_view_day = days[0]
    d = default_period()
    ss.setdefault("cal_from", d)
    ss.setdefault("cal_to", date.fromisoformat(run["to"]) if run else d)

    # ------------------------------------------------------------------ left: explorer
    with col_left, st.container(key="left"):
        data_last_fetched()
        gl, gr = st.columns([5, 1], vertical_alignment="center")
        gl.html('<div class="grp"><span>RUNS</span></div>')
        gr.button("", icon=":material/add:", key="new_run_top", help="New run", on_click=open_draft)
        with st.container(key="runs"):
            saved_runs_list(runs)

    # ------------------------------------------------------------------ middle
    with col_mid, st.container(key="midcard"):
        if run is None:
            empty_card("Set up a new run on the right and press Generate, or open a run on the left.")
        else:
            view_bar(run)
            c_day, c_res = st.columns(2)
            use_fc_tab = ss.result_tab == "Forecast days" and run.get("use_forecast")
            with c_day, st.container(key="dayview"):
                day_view_backtest(run, bt, days, models, use_fc_tab)
            with c_res, st.container(key="results"):
                results_backtest(run, bt, days, models)

    # ------------------------------------------------------------------ right: new run form / open run
    with col_right, st.container(key="right"):
        if run is None:
            new_run_form(runs)
        else:
            run_settings(run)


def new_run_form(runs):
    """Same layout as Run settings: name on top, settings, parameters, the action button at the bottom."""
    st.html('<div class="side-title">New run</div>')
    c = st.columns([0.08, 1])[1]
    c.html('<div class="muted" style="padding:0 0 2px">Name</div>')
    c.text_input("Run name", key="run_name", label_visibility="collapsed", placeholder=f"Run {next_run_id(runs)}")
    c.html('<div style="height:8px"></div>')
    group("PERIOD")
    period_picker()
    group("RUN")
    with st.container(key="runbox"):
        st.html('<div style="height:4px"></div>')
        c = st.columns([0.08, 1])[1]
        c.checkbox("Use forecast data when available", key="use_forecast")
        if ss.use_forecast:
            cutoff_row(c)
        c.html('<div class="muted" style="padding:6px 0 2px">Models</div>')
        for m in MODELS:
            c.checkbox(model_label(m), key=f"run_model_{m}")
        st.html('<div style="height:8px"></div>')
    parameters_panel()
    st.html('<div style="height:10px"></div>')
    c = st.columns([0.08, 1, 0.045])[1]
    problem = params_problem(current_params())
    no_model = not any(ss[f"run_model_{m}"] for m in MODELS)
    c.button("Generate", type="primary", key="generate", on_click=generate_run, width="stretch",
             disabled=bool(problem) or ss.cal_from is None or no_model)
    if problem:
        c.html(f'<div class="muted" style="color:#A1260D;padding-top:4px">{problem}</div>')


def cutoff_row(c, value=None):
    with c.container(key="cutoffrow" if value is None else "cutoffrow_view", horizontal=True,
                     vertical_alignment="center"):
        st.html('<div class="muted tip" title="Each day uses the latest forecast fetched before this '
                'time on the day before delivery">Cutoff</div>', width="content")
        options = [f"{h:02d}:00" for h in range(8, 15)]
        if value is None:
            st.selectbox("Cutoff", options, key="cutoff", label_visibility="collapsed", width=80)
        else:
            st.selectbox("Cutoff", options, index=options.index(value) if value in options else 0, disabled=True,
                         label_visibility="collapsed", width=80, key="view_cutoff")
        st.html('<div class="muted">the day before</div>', width="content")


def run_settings(run):
    """The open run's settings, read-only. Only the name can be changed (Update renames the run)."""
    st.html('<div class="side-title">Run settings</div>')
    k = f"name_{run['id']}"
    if k not in ss:
        ss[k] = run_name(run)
    c = st.columns([0.08, 1])[1]
    c.html('<div class="muted" style="padding:0 0 2px">Name</div>')
    with c.container(key="namerow", horizontal=True, vertical_alignment="center"):
        st.text_input("Run name", key=k, label_visibility="collapsed")
        st.button("Update", key="rename", type="primary", on_click=rename_run, args=(run["id"],))
    group("PERIOD")
    with st.container(key="periodfields"):
        c = st.columns([0.08, 1])[1]
        c.date_input("Period", value=(date.fromisoformat(run["from"]), date.fromisoformat(run["to"])),
                     format="DD.MM.YYYY", disabled=True, label_visibility="collapsed", key=f"view_period_{run['id']}")
        c.html('<div style="height:6px"></div>')
    group("RUN")
    with st.container(key="runbox"):
        st.html('<div style="height:4px"></div>')
        c = st.columns([0.08, 1])[1]
        c.checkbox("Use forecast data when available", value=bool(run.get("use_forecast")), disabled=True,
                   key=f"view_fc_{run['id']}")
        if run.get("use_forecast"):
            cutoff_row(c, run.get("cutoff", "11:00"))
        c.html('<div class="muted" style="padding:6px 0 2px">Models</div>')
        for m in MODELS:
            c.checkbox(model_label(m), value=m in run["models"], disabled=True, key=f"view_model_{m}_{run['id']}")
        st.html('<div style="height:8px"></div>')
    parameters_panel(run["params"])
    st.html('<div style="height:10px"></div>')
    c = st.columns([0.08, 1, 0.045])[1]
    c.button("New run from these settings", key="new_run_side", type="primary", icon=":material/add:",
             on_click=new_run, width="stretch")


def shift_day(days, step):
    i = days.index(ss.day_view_day) + step
    ss.day_view_day = days[max(0, min(len(days) - 1, i))]


def pick_day(days):
    d = ss.day_pick
    if d in days:
        ss.day_view_day = d


def day_nav(days, label):
    with st.container(key="daynav"):
        c0, c1, c2, c3, c4 = st.columns([2.5, 0.35, 0.4, 1.75, 0.35], vertical_alignment="center")
        c0.html(f'<div style="font-size:11px;letter-spacing:.04em;height:35px;display:flex;align-items:center">{label}</div>')
        if days:
            c1.button("", icon=":material/chevron_left:", key="prevday", on_click=shift_day, args=(days, -1))
            c2.html(f'<div class="muted" style="text-align:center">{ss.day_view_day:%a}</div>')
            ss.day_pick = ss.day_view_day
            c3.date_input("Day", key="day_pick", min_value=days[0], max_value=days[-1], format="DD.MM.YYYY",
                          label_visibility="collapsed", on_change=pick_day, args=(days,))
            c4.button("", icon=":material/chevron_right:", key="nextday", on_click=shift_day, args=(days, 1))


def day_view_backtest(run, bt, days, models, use_fc_tab):
    day_nav(days, "DAY VIEW")
    with st.container(key="daybody"):
        if not days:
            st.html('<div class="empty">No data for this period</div>')
            return
        d = ss.day_view_day
        pd_act = actual_day(d)
        v = run["params"]
        has_fc = use_fc_tab and d in bt["fc_days"]
        shown = visible(models)
        tiles, tables = (("", "") if not shown else forecast_results(bt, shown, [d]) if has_fc else
                         pf_results(bt, shown, [d]) if not use_fc_tab else ("", ""))
        if tiles:
            st.html(tiles)
            st.html('<div style="height:4px"></div>')
        if not use_fc_tab:
            price_chart(d, [(pd_act, PRICE, "solid", "Price")], "Day-ahead price (€/MWh)", "bt_price")
            model_chart(d, models, [(m, bt["pf"][m][d]["soc_in_period_MWh"], "solid") for m in models],
                        "State of charge (MWh)", "", "bt_soc", soc_range(v), prices=pd_act)
            model_chart(d, models, [(m, bt["pf"][m][d]["cashflow_in_period_eur"].cumsum(), "solid") for m in models],
                        "Cumulative profit (€)", "", "bt_cash", zero=True)
        elif d not in bt["fc_days"]:
            price_chart(d, [(pd_act, PRICE, "solid", "Cleared")], "Forecast vs cleared price (€/MWh)", "bt_price")
            empty_chart("Scheduled state of charge (MWh)", "No saved forecast for this day")
            empty_chart("Cumulative profit (€)", "No saved forecast for this day")
        else:
            fetched, pd_f = bt["fc_days"][d]
            price_chart(d, [(pd_f, "#8A8A8A", "dash", "Forecast"), (pd_act, PRICE, "solid", "Cleared")],
                        "Forecast vs cleared price (€/MWh)", "bt_price",
                        legend=[("Forecast", "#8A8A8A", "dash"), ("Cleared", PRICE, "line")])
            model_chart(d, models, [(m, bt["fc"][m][d]["schedule"]["soc_in_period_MWh"], "solid") for m in models],
                        "Scheduled state of charge (MWh)", f"from forecast {fetched:%d.%m %H:%M}", "bt_soc",
                        soc_range(v), prices=pd_f)
            chart_header("Cumulative profit (€)", split_key(models))
            split_chart({m: bt["pf"][m][d]["cashflow_in_period_eur"].cumsum() for m in models},
                        {m: bt["fc"][m][d]["realised"]["cashflow_in_period_eur"].cumsum() for m in models},
                        models, "bt_cash", day_range(d))
        if tables:
            st.html('<div style="height:8px;border-bottom:1px solid #F0F0F0"></div>')
            st.html(tables)


def results_backtest(run, bt, days, models):
    n_fc = len(bt["fc_days"])
    extra = f" · {n_fc} with forecast" if run.get("use_forecast") else ""
    st.html(f'<div class="pane-head">PERIOD RESULTS<span class="r">{len(days)} day'
            f'{"s" if len(days) != 1 else ""}{extra}</span></div>')
    fc_tab = ss.result_tab == "Forecast days"
    with st.container(key="resultsbody"):
        if not days:
            st.html('<div class="empty">No data for this period</div>')
            return
        shown = visible(models)
        tiles, tables = (("", '<div class="empty">No model shown</div>') if not shown else
                         forecast_results(bt, shown) if fc_tab else pf_results(bt, shown))
        if tiles:
            st.html(tiles)
        st.html('<div style="height:6px"></div>')
        n_chart_days = len(bt["fc_days"]) if fc_tab else len(days)
        if n_chart_days >= 3:  # a cumulative line over 1-2 days says nothing the tiles don't
            with st.container(key="periodchart"):
                c = st.columns([0.03, 1, 0.03])[1]
                with c:
                    period_chart(bt, days, models, fc_tab)
        st.html('<div style="height:8px;border-bottom:1px solid #F0F0F0"></div>')
        st.html(tables)


def period_chart_forecast(bt, models):
    """Forecast tab: one small chart per model, realised vs perfect foresight, over the forecast days."""
    chart_header("Cumulative profit (€)", split_key(models))
    days = sorted(bt["fc_days"])
    if not days:
        st.html('<div class="empty" style="height:140px;min-height:140px">No forecast days in this period</div>')
        return
    x = pd.DatetimeIndex([pd.Timestamp(d) for d in days])
    pf = {m: pd.Series(np.cumsum([bt["pf"][m][d]["cashflow_in_period_eur"].sum() for d in days]), index=x)
          for m in models}
    real = {m: pd.Series(np.cumsum([bt["fc"][m][d]["realised"]["cashflow_in_period_eur"].sum() for d in days]),
                         index=x) for m in models}
    split_chart(pf, real, models, "period_chart",
                (x[0] - pd.Timedelta(hours=14), x[-1] + pd.Timedelta(hours=14)), hourly=False, height=150)


def period_chart(bt, days, models, fc_tab):
    if fc_tab:
        period_chart_forecast(bt, models)
        return
    chart_header("Cumulative profit (€)", model_items(models))
    shown = visible(models)
    x = [pd.Timestamp(d) for d in days]
    fig = go.Figure()
    cum = {m: np.cumsum([bt["pf"][m][d]["cashflow_in_period_eur"].sum() for d in days]) for m in shown}
    for m in shown:
        fig.add_trace(go.Scatter(x=x, y=cum[m], name=model_label(m), line=dict(color=MODELS[m]["colour"], width=LINE_W),
                                 hovertemplate="€%{y:,.0f}"))
    fig.update_layout(
        height=150, margin=dict(l=44, r=6, t=4, b=20), paper_bgcolor="#FFFFFF", plot_bgcolor=PLOT_BG,
        font=dict(family="Segoe UI, sans-serif", size=11, color=TEXT2), showlegend=False,
        hovermode="x unified", hoverlabel=dict(font_size=11, bgcolor="#FFFFFF", bordercolor=BORDER))
    fig.update_xaxes(showgrid=False, showline=True, linecolor="#CECECE", fixedrange=True, tickformat="%d %b",
                     hoverformat="%a %d.%m.%Y", nticks=6,
                     range=[x[0] - pd.Timedelta(hours=14), x[-1] + pd.Timedelta(hours=14)])
    fig.update_yaxes(gridcolor=GRID, zeroline=False, fixedrange=True, tickprefix="€", tickformat=",.0f", nticks=5,
                     ticks="", showline=False)
    shade_below_zero(fig, list(cum.values()))
    show_fig(fig, "period_chart")


def eur0(x, sign=False):
    """Whole euros, for the headline numbers."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"€{abs(x):,.0f}"
    return ("−" + s) if x < 0 else (("+" + s) if sign else s)


def model_label(m):
    return "LP" if m == "LP" else "Greedy"


def table(header, rows):
    """rows: (label, [cells], css class) - class "" / "total" / "sub" / "h" (section title)."""
    h = "".join(f"<th>{x}</th>" for x in header)
    body = ""
    for label, cells, cls in rows:
        if cls == "h":
            body += f'<tr class="h"><td colspan="{len(header)}">{label}</td></tr>'
        else:
            body += f'<tr class="{cls}"><td>{label}</td>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>"
    return f'<div class="res-wrap"><table class="res"><tr>{h}</tr>{body}</table></div>'


def tile(title, models, values):
    """One headline tile: a row per model with its colour swatch."""
    rows = "".join(f'<div class="tr"><span class="sw" style="background:{MODELS[m]["colour"]}"></span>'
                   f'{model_label(m)}<b>{v}</b></div>' for m, v in zip(models, values))
    return f'<div class="tile"><div class="tl">{title}</div>{rows}</div>'


def tile_compare(title, big, sub):
    return f'<div class="tile"><div class="tl">{title}</div><div class="big">{big}</div><div class="tsub">{sub}</div></div>'


def tile_bars(title, models, values, labels):
    """Headline tile as vertical bars, one per model, value on top. Heights relative to the largest |value|."""
    top = max([abs(v) for v in values if not np.isnan(v)] or [0]) or 1
    cols = "".join(
        f'<div class="bcol"><div class="bval">{lab}</div>'
        f'<div class="bar" style="height:{0 if np.isnan(v) else max(2, abs(v) / top * 44):.0f}px;'
        f'background:{MODELS[m]["colour"]}"></div><div class="bname">{model_label(m)}</div></div>'
        for m, v, lab in zip(models, values, labels))
    return f'<div class="tile"><div class="tl">{title}</div><div class="bars">{cols}</div></div>'


def tile_pie(title, share, sub):
    """Pie: the full circle is LP (the optimum), the greedy slice is the share of it that greedy achieved."""
    deg = 0 if np.isnan(share) else min(max(share, 0), 1) * 360
    return (f'<div class="tile"><div class="tl">{title}</div><div class="piebox">'
            f'<div class="pie" style="background:conic-gradient({MODELS["Greedy"]["colour"]} 0deg {deg:.1f}deg, '
            f'{MODELS["LP"]["colour"]} {deg:.1f}deg 360deg)"></div>'
            f'<div><div class="big">{pct(share)}</div><div class="tsub">{sub}</div></div></div></div>')


def pf_results(bt, models, days=None, title="Results"):
    """Perfect foresight: 3 headline tiles and one short table. days: a subset (e.g. the one day in the
    Day view); None = the whole period."""
    T = {m: pf_totals(bt, m, days) for m in models}
    header = [title] + [model_label(m) for m in models]
    nets = [T[m]["net"] for m in models]
    tiles = [tile_bars("Net profit", models, nets, [eur0(v) for v in nets])]
    if "LP" in models and "Greedy" in models:
        gap = T["Greedy"]["net"] - T["LP"]["net"]
        share = T["Greedy"]["net"] / T["LP"]["net"] if T["LP"]["net"] else np.nan
        tiles.append(tile_pie("Greedy vs LP", share, f"of LP profit<br>{eur0(gap, sign=True)} net"))
    cycles = [T[m]["cycles"] for m in models]
    tiles.append(tile_bars("Full cycles", models, cycles, [num(v, d=1) for v in cycles]))

    def row(label, key, f=eur0, cls="", neg=False):
        return label, [f(-T[m][key] if neg else T[m][key]) for m in models], cls

    rows = [("MONEY (€)", [], "h"),
            row("Net profit", "net", cls="total"),
            row(tip("Revenue", "energy sold × price"), "revenue"),
            row(tip("Energy cost", "energy bought × price"), "cost", neg=True),
            row(tip("Degradation", "full cycles × degradation cost per cycle"), "degradation", neg=True)]
    rows += operation_rows({m: T[m] for m in models}, models, one_day=days is not None and len(days) == 1)
    return f'<div class="tiles">{"".join(tiles)}</div>', table(header, rows)


def tip(label, text):
    """Row label with a hover explanation (dotted underline)."""
    return f'<span class="tip" title="{text}">{label}</span>'


def operation_rows(P, models, one_day=False):
    """Operation and price rows, shared by both tabs. P: model -> period_numbers dict.
    one_day: leave out "Cycles per day" (for one day it equals full cycles)."""
    def row(label, key, f):
        return label, [f(P[m][key]) for m in models], ""

    one = lambda x: num(x, d=1)
    return [("OPERATION", [], "h"),
            row(tip("Full cycles", "energy charged + discharged ÷ (2 × capacity)"), "cycles", one),
            *([] if one_day else [row("Cycles per day", "cycles_per_day", one)]),
            row(tip("Active hours", "hours in which the battery charged or discharged"), "active_hours",
                lambda x: num(x, " h", d=1)),
            row(tip("Profit per cycle", "net profit ÷ full cycles"), "per_cycle", eur0),
            ("PRICES (€/MWh)", [], "h"),
            row(tip("Average sell price", "market price weighted by energy discharged"), "avg_sell", eur0),
            row(tip("Average buy price", "market price weighted by energy charged"), "avg_buy", eur0),
            row(tip("Average price spread", "average sell price − average buy price"), "spread", eur0)]


def tile_vs_optimum(models, real, pf, opt):
    """Wide tile: per model one bar as tall as the optimum, split into realised (solid), lost to forecast error
    (light) and lost to the model itself (hatched) - the gap between its own perfect foresight and the optimum.
    Next to the bars a key in the same top-to-bottom order, with each model's amounts in its own colour."""
    def bar(m):
        col = MODELS[m]["colour"]
        if opt <= 0:
            return '<div class="sbar"></div>'
        r = min(max(real[m], 0), opt)        # segments are clamped to 0..optimum; the key shows the true values
        h = min(max(pf[m], r), opt)
        seg = lambda v, style: f'<div style="height:{v / opt * 64:.1f}px;{style}"></div>' if v > 0 else ""
        return ('<div class="sbar">' + seg(opt - h, "background:" + HATCH) + seg(h - r, f"background:{col}59")
                + seg(r, f"background:{col}") + "</div>")

    bars = "".join(f'<div class="bgroup">{bar(m)}<div class="gname">{MODELS[m]["name"].split()[0]}</div></div>'
                   for m in models)
    lines = [("Lost to model", lambda m: HATCH, lambda m: opt - pf[m]),
             ("Lost to forecast error", lambda m: MODELS[m]["colour"] + "59", lambda m: pf[m] - real[m]),
             ("At clearing prices", lambda m: MODELS[m]["colour"], lambda m: real[m])]
    head = ("<tr><td></td>" + "".join(f'<td class="vo-m">{MODELS[m]["name"].split()[0]}</td>' for m in models)
            + "</tr>") if len(models) > 1 else ""
    body = "".join(
        f'<tr{" class=vo-real" if name == "At clearing prices" else ""}><td>{name}</td>'
        + "".join(f'<td class="vo-v"><span class="sw" style="background:{sw(m)}"></span>{eur0(val(m))}</td>'
                  for m in models) + "</tr>"
        for name, sw, val in lines)
    return (f'<div class="tile wide"><div class="tl">Result vs optimum {eur0(opt)}</div>'
            f'<div class="vo"><div class="vo-bars">{bars}</div><table class="vo-key">{head}{body}</table></div></div>')


def tile_captured(models, share):
    """Small pie per model: full circle = perfect foresight profit, solid slice = the realised share of it."""
    rows = ""
    for m in models:
        v = share[m]
        deg = 0 if np.isnan(v) else min(max(v, 0), 1) * 360
        col = MODELS[m]["colour"]
        rows += (f'<div class="pierow"><div class="pie sm" style="background:conic-gradient({col} 0deg {deg:.1f}deg, '
                 f'{col}59 {deg:.1f}deg 360deg)"></div><span>{model_label(m)}</span><b>{pct(v)}</b></div>')
    return (f'<div class="tile share"><div class="tl">Share captured</div>{rows}'
            f'<div class="tsub" style="font-size:11px">of the optimum</div></div>')


def forecast_results(bt, models, days=None):
    """Forecast days: realised vs perfect foresight bars + share-captured pies, and one short table.
    days: a subset (e.g. the one day in the Day view); None = all forecast days of the period."""
    if not bt["fc_days"]:
        return "", '<div class="empty">No forecast days in this period</div>'
    one_day = days is not None and len(days) == 1
    F = {m: fc_totals(bt, m, days) for m in models}
    header = ["Results"] + [model_label(m) for m in models]
    real = {m: F[m]["real"]["net"] for m in models}
    pf = {m: F[m]["hind"]["net"] for m in models}
    opt = F[models[0]]["opt"]
    share = {m: real[m] / opt if opt > 0 else np.nan for m in models}
    tiles = [tile_vs_optimum(models, real, pf, opt), tile_captured(models, share)]
    rows = [("MONEY (€)", [], "h"),
            (tip("Optimum", "LP with perfect foresight: the most the battery could have made"),
             [eur0(opt) for m in models], ""),
            (tip("Lost to model", "optimum − the model's own perfect-foresight result"),
             [eur0(opt - pf[m]) for m in models], ""),
            (tip("Lost to forecast error", "the model's own perfect-foresight result − net profit at clearing prices"),
             [eur0(pf[m] - real[m]) for m in models], ""),
            (tip("Net profit at clearing prices", "the forecast-based schedule valued at the day-ahead clearing prices"),
             [eur0(real[m]) for m in models], "total"),
            (tip("Share of optimum captured", "net profit at clearing prices ÷ optimum"), [pct(share[m]) for m in models], ""),
            (tip("Expected net profit", "what the schedule promised, valued at forecast prices"),
             [eur0(F[m]["expected"]) for m in models], "")]
    rows += operation_rows({m: F[m]["real"] for m in models}, models, one_day=one_day)
    return f'<div class="tiles">{"".join(tiles)}</div>', table(header, rows)


# ---------------------------------------------------------------- period picker (Streamlit's own date range input)
def sync_period():
    r = ss.period_range or ()
    ss.cal_from = r[0] if len(r) > 0 else None
    ss.cal_to = r[1] if len(r) > 1 else None


def period_picker():
    if "period_range" not in ss:
        ss.period_range = (ss.cal_from, ss.cal_to or ss.cal_from)
    with st.container(key="periodfields"):
        c = st.columns([0.08, 1])[1]
        c.date_input("Period", key="period_range", min_value=FIRST_DATA_DAY, max_value=LAST_DATA_DAY,
                     format="DD.MM.YYYY", label_visibility="collapsed", on_change=sync_period)
        c.html('<div style="height:6px"></div>')


# =====================================================================================================
#                                              DAY AHEAD
# =====================================================================================================
def today_fetches():
    """Forecast fetches made today that cover the whole delivery day (tomorrow), newest first."""
    return [f for f in list_fetches(df_fc)
            if f.date() == TODAY.date() and forecast_for_day(df_fc, f, DELIVERY_DAY) is not None]


def forecast_part(fetched_at, delivery):
    """The part of one fetch that falls on the delivery day (a fetch from yesterday may cover only its start)."""
    start = pd.Timestamp(delivery, tz=TIMEZONE)
    end = start + pd.DateOffset(days=1)
    df = df_fc[(df_fc["fetched_at"] == fetched_at) & (df_fc["target_time"] >= start) & (df_fc["target_time"] < end)]
    return pd.Series(df["price_eur_per_mwh"].to_numpy(), index=pd.DatetimeIndex(df["target_time"]))


def recent_fetches(delivery, until):
    """Fetches from the 24 hours up to `until` that say anything about the delivery day, oldest first."""
    return sorted(f for f in list_fetches(df_fc) if until - pd.Timedelta(hours=24) < f <= until
                  and len(forecast_part(f, delivery)) > 0)


def fetches_for(delivery, until=None):
    """All saved fetches from the day before delivery that cover the whole delivery day (optionally up to a time),
    oldest first: how the forecast for that day evolved."""
    day_before = delivery - timedelta(days=1)
    return sorted(f for f in list_fetches(df_fc) if f.date() == day_before and (until is None or f <= until)
                  and forecast_for_day(df_fc, f, delivery) is not None)


def main_model(s):
    """Day ahead runs one model. (Older schedules stored two: the LP one is the schedule.)"""
    return "LP" if "LP" in s["models"] else s["models"][0]


def schedule_status(s):
    """Locked -> Awaiting prices -> Prices published (ENTSO-E clearing prices are in) -> Cleared (after Show market result)."""
    if s.get("settled_at"):
        return "Cleared"
    act = actual_day(date.fromisoformat(s["delivery"]))
    if act is not None and len(act) == len(s["forecast"]):
        return "Prices published"
    return "Awaiting prices"


def sched_id(s):
    """Schedules saved before ids existed were one per day: their id comes from the delivery day."""
    return s.get("id") or "d" + s["delivery"].replace("-", "")


def bess_of(s):
    return s.get("bess") or "BESS 1"


def sched_title(bess, d):
    return f"{bess} – {d:%d.%m.%Y}"


def read_schedules():
    """Locked schedules, newest delivery first (then newest locked first)."""
    return sorted(read_json(SCHEDULES_PATH), key=lambda s: (s["delivery"], s.get("locked_at", "")), reverse=True)


def default_bess(schedules):
    """The name a new schedule gets if none is typed: the battery of the latest schedule."""
    return bess_of(schedules[0]) if schedules else "BESS 1"


def discard_draft():
    if ss.draft and not ss.draft.get("locked"):
        ss.draft = None


def draft_is_current():
    """The draft was generated with the settings now chosen (else it has to be generated again)."""
    return bool(ss.draft) and ss.draft["delivery"] == str(DELIVERY_DAY) and ss.draft["params"] == current_params() and ss.draft["models"] == [ss.da_model] and \
        ss.draft["fetched_at"] == (ss.fc_choice.isoformat() if ss.get("fc_choice") is not None else None)


def generate_schedule():
    fetched_at = ss.fc_choice
    pd_f = forecast_for_day(df_fc, fetched_at, DELIVERY_DAY)
    v = current_params()
    items = tuple(sorted(model_params(v).items()))
    m = ss.da_model
    sched = run_model(m, pd_f, items)
    ss.draft = {"delivery": str(DELIVERY_DAY), "fetched_at": fetched_at.isoformat(), "params": v, "models": [m],
                "forecast": pd_f.tolist(), "index": [t.isoformat() for t in pd_f.index],
                "schedules": {m: {c: sched[c].tolist() for c in ["charge_MWh", "discharge_MWh",
                                                                 "soc_in_period_MWh", "cashflow_in_period_eur"]}},
                "expected": {m: float(sched["cashflow_in_period_eur"].sum())}}
    ss.da_selected = ss.da_open_draft


def gate_closed(d=None):
    """Has the SDAC auction for delivery day d closed (13:00 Bulgarian time the day before)?"""
    d = d or DELIVERY_DAY
    return pd.Timestamp.now(tz=TIMEZONE) >= pd.Timestamp(d, tz=TIMEZONE) - pd.Timedelta(hours=24 - GATE_HOUR)


def lock_schedule():
    if gate_closed(date.fromisoformat(ss.draft["delivery"])):  # the page may have been open since before 13:00
        return
    schedules = read_json(SCHEDULES_PATH)
    now = pd.Timestamp.now(tz=TIMEZONE)
    sid = f"s{now.value // 10**6}"
    bess = ss.get("bess_name", "").strip() or default_bess(read_schedules())
    schedules.append(dict(ss.draft, id=sid, bess=bess, locked=True, locked_at=now.isoformat()))
    write_json(SCHEDULES_PATH, schedules)
    ss.da_drafts.pop(ss.da_open_draft, None)
    ss.da_open_draft = None
    ss.draft = None
    ss.da_selected = sid


def update_schedule(sid, **changes):
    schedules = read_json(SCHEDULES_PATH)
    for s in schedules:
        if sched_id(s) == sid:
            s.update(changes)
    write_json(SCHEDULES_PATH, schedules)


def run_settlement(sid):
    """Settle a locked schedule: from now on its results are shown (computed from the stored schedule and the
    published ENTSO-E prices)."""
    update_schedule(sid, settled_at=pd.Timestamp.now(tz=TIMEZONE).isoformat())


def rename_schedule(sid):
    name = ss[f"name_sch_{sid}"].strip()
    if name:
        update_schedule(sid, bess=name)


def delete_schedule(sid):
    write_json(SCHEDULES_PATH, [s for s in read_json(SCHEDULES_PATH) if sched_id(s) != sid])
    if ss.get("da_selected") == sid:
        ss.da_selected = None


# Several new schedules can be set up at once. The one open on the right uses the live form (widget keys);
# the others keep a copy of their form in ss.da_drafts until they are opened again.
def draft_form_keys():
    return ["bess_name", "da_model", "fc_choice", "draft"] + [f"p_{k}_{e}" for k, *_ in PARAM_SPECS for e in "sn"]


def blank_draft_form():
    d = persistent_defaults()
    return {k: d.get(k) for k in draft_form_keys()}


def stash_open_draft():
    """Copy the open draft's form out of the widgets (before another schedule is opened)."""
    did = ss.get("da_open_draft")
    if did in ss.get("da_drafts", {}):
        ss.da_drafts[did] = {k: ss.get(k) for k in draft_form_keys()}
    ss.da_open_draft = None


def open_draft_schedule(did):
    stash_open_draft()
    for k, v in ss.da_drafts[did].items():
        ss[k] = v
    ss.da_open_draft = did
    ss.da_selected = did


def open_new_schedule():
    stash_open_draft()
    ss.da_draft_n = ss.get("da_draft_n", 0) + 1
    did = f"n{ss.da_draft_n}"
    ss.da_drafts = {did: blank_draft_form(), **ss.get("da_drafts", {})}  # newest on top
    open_draft_schedule(did)


def discard_new_schedule(did):
    ss.da_drafts.pop(did, None)
    if ss.get("da_open_draft") == did:
        ss.da_open_draft = None
        ss.draft = None
    if ss.get("da_selected") == did:
        ss.da_selected = None


def select_schedule(item):
    if item in ss.get("da_drafts", {}):
        open_draft_schedule(item)
    else:
        stash_open_draft()
        ss.da_selected = item


def draft_row(did):
    """Name and status of a schedule being set up (the open one from the live form)."""
    form = {k: ss.get(k) for k in ("bess_name", "draft")} if did == ss.get("da_open_draft") else ss.da_drafts[did]
    return (form.get("bess_name") or "").strip(), "Draft" if form.get("draft") else "Not generated"


def sched_frames(s):
    idx = pd.DatetimeIndex([pd.Timestamp(t) for t in s["index"]]).tz_convert(TIMEZONE)
    pd_f = pd.Series(s["forecast"], index=idx)
    frames = {m: pd.DataFrame(s["schedules"][m], index=idx) for m in s["models"]}
    for m in frames:
        frames[m]["price_eur"] = pd_f.to_numpy()
    return pd_f, frames


def grid_flows(frame, P):
    """Grid-side energy per period (what is bought from / sold to the market), from the battery-side schedule:
    bought = charge / eff_in, sold = discharge x eff_out (same as in the cash-flow formula)."""
    eff_in, eff_out = efficiencies(P)
    return frame["charge_MWh"] / eff_in, frame["discharge_MWh"] * eff_out


def schedule_xlsx(s, bess):
    """The schedule as an Excel sheet: a short header (battery, day, model, forecast, expected profit), then one
    row per period with grid-side quantities - what goes to the trading platform / TSO."""
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    m = main_model(s)
    pd_f, frames = sched_frames(s)
    v, P = s["params"], model_params(s["params"])
    buy, sell = grid_flows(frames[m], P)
    dt = P["PERIOD_HOUR_VALUE_h"]
    idx = pd_f.index
    d = date.fromisoformat(s["delivery"])
    df = pd.DataFrame({
        "Period start": idx.strftime("%H:%M"),
        "Period end": (idx + pd.Timedelta(hours=dt)).strftime("%H:%M"),
        "Buy (MWh)": buy.round(4).to_numpy(),
        "Sell (MWh)": sell.round(4).to_numpy(),
        "Net (MW)": ((sell - buy) / dt).round(3).to_numpy(),
        "State of charge (MWh)": frames[m]["soc_in_period_MWh"].round(4).to_numpy(),
        "Forecast price (€/MWh)": pd_f.round(2).to_numpy(),
        "Period start (UTC)": idx.tz_convert("UTC").strftime("%Y-%m-%d %H:%M"),  # unique on clock-change days
    })
    fetched = pd.Timestamp(s["fetched_at"]).tz_convert(TIMEZONE)
    locked = (f"{pd.Timestamp(s['locked_at']).tz_convert(TIMEZONE):%d.%m.%Y %H:%M}" if s.get("locked_at")
              else "not locked (draft)")
    info = [
        ("Battery", bess),
        ("Delivery day", f"{d:%a %d.%m.%Y}"),
        ("Market", "Bulgaria day-ahead (SDAC), 15-minute periods"),
        ("Model", model_label(m)),
        ("Forecast", f"{FORECAST_SOURCE}, fetched {fetched:%d.%m.%Y %H:%M}"),
        ("Locked", locked),
        ("Battery settings", f"{v['power']:g} MW, {v['capacity']:g} MWh, round-trip efficiency {v['efficiency']:g}%, "
                             f"SoC {v['soc_min']:g}–{v['soc_max']:g} MWh, degradation €{v['degradation']:g}/cycle"),
        ("Expected net profit", f"€{s['expected'][m]:,.0f}"),
    ]
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        top = len(info) + 2
        df.to_excel(xw, sheet_name="Schedule", index=False, startrow=top)
        ws = xw.sheets["Schedule"]
        ws.cell(1, 1, f"Schedule – {bess} – delivery {d:%d.%m.%Y}").font = Font(bold=True, size=13)
        for i, (k, val) in enumerate(info, start=2):
            ws.cell(i, 1, k).font = Font(bold=True)
            ws.cell(i, 2, val)
        fill = PatternFill("solid", fgColor="E6E6E6")
        for c in range(1, len(df.columns) + 1):
            cell = ws.cell(top + 1, c)
            cell.fill, cell.font = fill, Font(bold=True)
            cell.alignment = Alignment(horizontal="center", wrap_text=True)
            ws.column_dimensions[get_column_letter(c)].width = 15
        ws.column_dimensions["A"].width = 20
        ws.freeze_panes = ws.cell(top + 2, 1)
    return buf.getvalue()


LIVE_STATUSES = ("Not generated", "Draft", "Awaiting prices")


def status_chip(status):
    """Status chip; schedules still waiting on new data (forecasts or prices) get a pulsing blue dot."""
    cls = " ready" if status == "Prices published" else ""
    if status in LIVE_STATUSES:
        return f'<span class="chip"><span class="pulse"></span>{status}</span>'
    return f'<span class="chip{cls}">{status}</span>'


def schedules_list(schedules):
    """Same list style as the backtest runs: BESS – delivery day, status chip; click to open, x to delete.
    The schedule being set up (if any) is on top."""
    st.html(f'<style>.st-key-runitem_sch_{ss.da_selected} {{background:#E4E6F1; outline:1px solid #0090F1;'
            f' outline-offset:-1px}}</style>')
    rows = []
    for did in ss.da_drafts:
        name, status = draft_row(did)
        rows.append((did, sched_title(name or "Unnamed BESS", DELIVERY_DAY), not name, status,
                     discard_new_schedule, (did,)))
    for s in schedules:
        sid = sched_id(s)
        rows.append((sid, sched_title(bess_of(s), date.fromisoformat(s["delivery"])), False, schedule_status(s),
                     delete_schedule, (sid,)))
    for item, title, unnamed, status, on_delete, args in rows:
        cls = " ready" if status == "Prices published" else ""
        with st.container(key=f"runitem_sch_{item}", horizontal=True, vertical_alignment="center"):
            st.button("load", key=f"load_sch_{item}", on_click=select_schedule, args=(item,))  # covers the row
            st.html(f'<div class="ri-name{" ri-unnamed" if unnamed else ""}">{html.escape(title)}</div>'
                    f'<div class="ri-sub">{status_chip(status)}</div>', width="stretch")
            st.button("", icon=":material/close:", key=f"del_sch_{item}", type="tertiary",
                      help="Discard" if item in ss.da_drafts else "Delete", on_click=on_delete, args=args)


def day_ahead():
    schedules = read_schedules()
    by_id = {sched_id(s): s for s in schedules}
    fetches = today_fetches()
    if fetches and ss.get("fc_choice") not in fetches:
        ss.fc_choice = fetches[0]  # latest
    if not fetches:
        ss.fc_choice = None

    ss.setdefault("da_drafts", {})
    sel = ss.get("da_selected")
    if sel not in ss.da_drafts and sel not in by_id:
        # nothing valid open: a schedule being set up, else the latest one, else start a new one
        if ss.da_drafts:
            open_draft_schedule(next(iter(ss.da_drafts)))
        elif schedules:
            ss.da_selected = sched_id(schedules[0])
        else:
            open_new_schedule()
        sel = ss.da_selected
    if sel in ss.da_drafts and ss.get("da_open_draft") != sel:
        open_draft_schedule(sel)
    new_status = "Draft" if ss.draft else "Not generated"

    # ------------------------------------------------------------------ left: schedules
    with col_left, st.container(key="left"):
        data_last_fetched()
        gl, gr = st.columns([5, 1], vertical_alignment="center")
        gl.html('<div class="grp"><span>SCHEDULES</span></div>')
        gr.button("", icon=":material/add:", key="new_sched_top", help="New schedule", on_click=open_new_schedule)
        with st.container(key="schedules"):
            schedules_list(schedules)

    sched = by_id.get(sel)                         # a locked schedule, or None (one being set up)
    plan = sched or ss.draft                       # what the left pane shows
    bess = bess_of(sched) if sched else (ss.get("bess_name", "").strip() or "Unnamed BESS")

    # ------------------------------------------------------------------ middle
    with col_mid, st.container(key="midcard"):
        if plan is None and ss.get("fc_choice") is None:
            empty_card(f"No forecast for {DELIVERY_DAY:%a %d.%m.%Y} yet.")
        else:
            status_bar(plan, schedule_status(sched) if sched else new_status, bess)
            c_day, c_res = st.columns(2)
            with c_day, st.container(key="dayview"):
                plan_pane(plan, sched, fetches)
            with c_res, st.container(key="results"), st.container(key="dayahead"):
                settlement(sched)

    # ------------------------------------------------------------------ right
    with col_right, st.container(key="right"):
        if sched is None:
            new_schedule_form(fetches, schedules)
        else:
            schedule_settings(sched)


def status_bar(plan, status, bess):
    """Top bar of the middle card: which battery and delivery day, its status, and the schedule download."""
    d = date.fromisoformat(plan["delivery"]) if plan else DELIVERY_DAY
    cls = " ready" if status == "Prices published" else ""
    with st.container(key="viewbar", horizontal=True, vertical_alignment="center"):
        st.html(f'<div class="vb-day">{html.escape(bess)} – delivery {d:%a %d.%m.%Y}'
                f'{status_chip(status)}</div>')
        if plan is not None:
            m = main_model(plan)
            st.html('<div class="vb-right"></div>')
            st.download_button("Download schedule (Excel)", schedule_xlsx(plan, bess), icon=":material/download:",
                               file_name=f"schedule_{re.sub(r'[^A-Za-z0-9]+', '_', bess).strip('_')}_BG_{plan['delivery']}_{m}.xlsx",
                               mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                               key="download", help="Per period: energy to buy / sell (grid side), net MW, "
                                                    "state of charge. For the trading platform and the TSO.")


def new_schedule_form(fetches, schedules):
    st.html('<div class="side-title">New schedule</div>')
    c = st.columns([0.08, 1])[1]
    c.html('<div class="muted" style="padding:0 0 2px">BESS name</div>')
    c.text_input("BESS name", key="bess_name", label_visibility="collapsed", placeholder=default_bess(schedules))
    c.html('<div style="height:8px"></div>')
    closed = gate_closed()
    gate_day = "today" if DELIVERY_DAY - timedelta(days=1) == TODAY.date() else "tomorrow"
    hint = ("The auction for this day has closed: reload the page for the next one." if closed else
            f"The next open auction. Lock before it closes {gate_day} at 13:00.")
    st.html(f'<div class="row"><span class="muted">Delivery day</span><span class="r" style="color:{TEXT}">'
            f'{DELIVERY_DAY:%a %d.%m.%Y}</span></div>'
            f'<div class="muted" style="padding:2px 12px 8px 24px;font-size:12px">{hint}</div>')
    group("FORECAST TO SCHEDULE ON")
    with st.container(key="fetchlist"):
        if fetches:
            st.radio("Forecast", fetches, key="fc_choice", label_visibility="collapsed", on_change=discard_draft,
                     format_func=lambda f: f"Fetched {f:%d.%m.%Y %H:%M}")
        else:
            st.html('<div class="muted" style="padding:6px">No forecast covering the whole day fetched today</div>')
    st.html('<div style="height:8px"></div>')
    group("MODEL")
    with st.container(key="runbox"):
        st.html('<div style="height:4px"></div>')
        c = st.columns([0.08, 1])[1]
        c.radio("Model", list(MODELS), key="da_model", label_visibility="collapsed",
                format_func=lambda m: {"LP": "LP: optimal schedule for the forecast",
                                       "Greedy": "Greedy: simple heuristic"}[m])
        st.html('<div style="height:6px"></div>')
    parameters_panel()
    st.html('<div style="height:10px"></div>')
    problem = params_problem(current_params())
    current = draft_is_current()
    c = st.columns([0.08, 1, 0.045])[1]
    c.button("Generate schedule", key="gen_sched", width="stretch", on_click=generate_schedule,
             disabled=not fetches or bool(problem) or current)
    c.html('<div style="height:4px"></div>')
    c.button("Lock in schedule", key="lock", type="primary", width="stretch", on_click=lock_schedule,
             disabled=not current or closed)
    if problem:
        c.html(f'<div class="muted" style="color:#A1260D;padding-top:4px">{problem}</div>')
    elif closed:
        pass
    elif ss.draft and not current:
        c.html('<div class="muted" style="padding-top:4px">The forecast or settings changed since the draft was '
               'generated. Generate again to lock.</div>')


def schedule_settings(s):
    """A locked schedule, read-only: what it was generated with."""
    st.html('<div class="side-title">Locked schedule</div>')
    sid = sched_id(s)
    k = f"name_sch_{sid}"
    if k not in ss:
        ss[k] = bess_of(s)
    c = st.columns([0.08, 1])[1]
    c.html('<div class="muted" style="padding:0 0 2px">BESS name</div>')
    with c.container(key="namerow", horizontal=True, vertical_alignment="center"):
        st.text_input("BESS name", key=k, label_visibility="collapsed")
        st.button("Update", key="rename_sch", type="primary", on_click=rename_schedule, args=(sid,))
    rows = [("Delivery day", f"{date.fromisoformat(s['delivery']):%a %d.%m.%Y}"),
            ("Model", model_label(main_model(s))),
            ("Forecast", f"fetched {pd.Timestamp(s['fetched_at']).tz_convert(TIMEZONE):%d.%m.%Y %H:%M}"),
            ("Locked", f"{pd.Timestamp(s['locked_at']).tz_convert(TIMEZONE):%d.%m.%Y %H:%M}")]
    st.html("".join(f'<div class="row"><span class="muted">{a}</span><span class="r" style="color:{TEXT}">{b}</span>'
                    f'</div>' for a, b in rows) + '<div style="height:8px"></div>')
    parameters_panel(s["params"])


# ---------------------------------------------------------------- day ahead charts and tiles
CHARGE, DISCHARGE = "#3DB67B", "#C95E9C"
EXPECTED, REALISED = "#9A9A9A", "#3DB67B"  # day ahead: the plan (grey) vs what actually happened (green)


VIEWED = "#2F80ED"  # the fetch picked on the slider


def forecast_chart(d, viewed, others, key, live=False):
    """How the forecast for the day evolved: the fetch picked on the slider (blue), the other fetches of the
    last 24 hours faint behind it (optional). viewed: (time, Series)."""
    legend = [(f"Fetched {viewed[0]:%d.%m %H:%M}", VIEWED, "line")]
    if others:
        legend.append(("Other fetches", PRICE, "light"))
    title = "Forecast price (€/MWh)"
    if live and fc_last is not None:
        title += (f'<span class="live-note"><span class="pulse"></span>Live · last received '
                  f'{fc_last:%d.%m %H:%M}</span>')
    chart_header(title, legend)
    fig = base_fig(160, *day_range(d))
    for f, s in others:
        fig.add_trace(go.Scatter(x=xs(s.index), y=s.to_numpy(), line=dict(color="#C9C6DD", width=1, shape="hv"),
                                 hoverinfo="skip"))
    s = viewed[1]
    fig.add_trace(go.Scatter(x=xs(s.index), y=s.to_numpy(), name=f"Fetched {viewed[0]:%H:%M}",
                             line=dict(color=VIEWED, width=1.5, shape="hv"), hovertemplate="€%{y:.2f}"))
    show_fig(fig, key)


def schedule_chart(d, frame, P, key, prices=None, price_label="Forecast price"):
    """What the battery does: energy bought (charging, below 0) and sold (discharging, above 0), grid side, in MW.
    prices: a forecast drawn behind the bars (own hidden scale), to see where in the price curve we trade."""
    buy, sell = grid_flows(frame, P)
    dt = P["PERIOD_HOUR_VALUE_h"]
    legend = [("Discharge (sell)", DISCHARGE, "box"), ("Charge (buy)", CHARGE, "box")]
    if prices is not None:
        legend.append((price_label, PRICE_BG, "line"))
    chart_header("Schedule (MW)", legend)
    fig = base_fig(150, *day_range(d))
    yax = "y"
    if prices is not None:
        add_price_bg(fig, xs(prices.index), prices.to_numpy())
        fig.data[-1].hovertemplate, fig.data[-1].hoverinfo, fig.data[-1].name = "€%{y:.2f}", None, "Price"
        yax = "y2"
    x = xs(frame.index) + pd.Timedelta(hours=dt / 2)
    w = dt * 3600 * 1000 * 0.85
    fig.add_trace(go.Bar(x=x, y=(sell / dt).to_numpy(), marker_color=DISCHARGE, width=w, name="Discharge",
                         yaxis=yax, hovertemplate="%{y:.2f} MW"))
    fig.add_trace(go.Bar(x=x, y=-(buy / dt).to_numpy(), marker_color=CHARGE, width=w, name="Charge",
                         yaxis=yax, hovertemplate="%{y:.2f} MW"))
    fig.update_layout(barmode="relative", bargap=0)
    zero = dict(zeroline=True, zerolinecolor="#9A98B0", zerolinewidth=1)
    fig.update_layout(yaxis2=zero) if yax == "y2" else fig.update_yaxes(**zero)
    show_fig(fig, key)


def plan_pane(plan, sched, fetches):
    """Before locking: is tomorrow worth scheduling? The forecast (and how it moved), the plan, what it should earn.
    For a locked schedule: the same, as it was locked."""
    if plan is not None:
        d = date.fromisoformat(plan["delivery"])
        pd_f, frames = sched_frames(plan)
        m, P = main_model(plan), model_params(plan["params"])
        fetched = pd.Timestamp(plan["fetched_at"]).tz_convert(TIMEZONE)
    else:
        d, frames, m, P = DELIVERY_DAY, None, ss.da_model, model_params(current_params())
        fetched = ss.fc_choice
        pd_f = forecast_for_day(df_fc, fetched, d)
    # the slider: every fetch of the last 24 hours (before locking: up to now; locked: up to the lock)
    until = pd.Timestamp.now(tz=TIMEZONE) if sched is None else pd.Timestamp(sched["locked_at"]).tz_convert(TIMEZONE)
    recent = recent_fetches(d, until)
    if fetched is not None and fetched not in recent:
        recent = sorted(recent + [fetched])
    view_key = f"fc_view_{sched_id(sched) if sched else ss.da_selected}"
    if ss.get(view_key) not in recent:
        ss[view_key] = fetched if fetched in recent else recent[-1]
    viewed = ss[view_key]
    others = [(f, forecast_part(f, d)) for f in recent if f != viewed] if ss.show_other_fetches else []

    st.html('<div class="pane-head">FORECAST AND PLAN</div>')
    with st.container(key="daybody"):
        if frames is not None:
            E = pf_totals(expected_bt(plan), m)
            R = None
            if sched is not None and schedule_status(sched) == "Cleared":
                R = fc_totals(settled_bt(sched), m, [d])["real"]
            st.html(f'<div class="tiles da">{tile_waterfall(E, waterfall_scale(E, R))}'
                    f'{tile_pricestrip([("Plan", pd_f, E["avg_buy"], E["avg_sell"], EXPECTED)], "")}</div>')
            st.html(table(["Plan", "Expected"], compare_rows(E, pd_f)))
        forecast_chart(d, (viewed, forecast_part(viewed, d)), others, "da_price", live=sched is None)
        if len(recent) > 1:
            with st.container(key="fetchrow", horizontal=True, vertical_alignment="center"):
                st.html('<div class="muted tip" style="white-space:nowrap" title="Browse the forecasts of the last '
                        '24 hours. Older fetches may cover only part of the day.">Fetched at</div>', width="content")
                st.select_slider("Forecast fetched at", recent, key=view_key, label_visibility="collapsed",
                                 format_func=lambda f: f"{f:%d.%m %H:%M}")
                st.toggle("Other fetches", key="show_other_fetches", width="content")
        if frames is None:
            empty_chart("Expected cumulative profit (€)", "Generate a schedule to see the plan")
            empty_chart("Schedule (MW)", "Generate a schedule to see the plan")
            return
        col = MODELS[m]["colour"]
        cash_chart(d, [(frames[m]["cashflow_in_period_eur"].cumsum(), EXPECTED, "Expected")],
                   "Expected cumulative profit (€)", "da_cash")
        if sched is None:  # draft: the forecast picked on the slider
            bg, bg_label = forecast_part(viewed, d), f"Forecast fetched {viewed:%H:%M}"
        else:  # locked: the forecast the schedule was made on
            bg, bg_label = pd_f, f"Forecast used, fetched {fetched:%d.%m %H:%M}"
        schedule_chart(d, frames[m], P, "da_sched", prices=bg, price_label=bg_label)
        model_chart(d, [m], [(m, frames[m]["soc_in_period_MWh"], "solid")], "State of charge (MWh)", "",
                    "da_soc", soc_range(plan["params"]), prices=pd_f)


def waterfall_rows(N):
    """Revenue, then the costs taken off it, down to net profit: (label, start, end, value, is_cost)."""
    r, c, g = N["revenue"], N["cost"], N["degradation"]
    return [("Revenue", 0, r, r, False), ("Energy cost", r - c, r, -c, True),
            ("Degradation", r - c - g, r - c, -g, True), ("Net profit", 0, r - c - g, r - c - g, False)]


def waterfall_scale(*numbers):
    """One € scale for both panes, so the plan and the settlement bars can be compared."""
    vals = [v for N in numbers if N for _, a, b, _, _ in waterfall_rows(N) for v in (a, b)]
    return min(0, min(vals)), max(vals) or 1


def tile_waterfall(N, scale, plan=None):
    """A: revenue minus costs = net profit. One bar per line of the table, each starting where the previous ended.
    N: the plan's numbers (grey). plan given: N is the settlement - each line gets the plan bar (grey, top)
    and the realised bar (green, under it), so the two can be compared in place."""
    lo, hi = scale
    pos = lambda v: (v - lo) / (hi - lo) * 100

    def bar(a, b, colour):
        x0, x1 = sorted((pos(a), pos(b)))
        return f'<div class="wf-bar" style="left:{x0:.1f}%;width:{max(x1 - x0, 0.4):.1f}%;background:{colour}"></div>'

    pairs = zip(waterfall_rows(plan), waterfall_rows(N)) if plan else ((None, r) for r in waterfall_rows(N))
    rows = ""
    for p, (label, a, b, v, cost) in pairs:
        bold = " b" if label == "Net profit" else ""
        if p:
            bars = bar(p[1], p[2], "#CFCFCF" if cost else EXPECTED) + bar(a, b, "#A9DFC3" if cost else REALISED)
            vals = (f'<span class="wf-v{bold}"><span class="wf-vp">{eur0(p[3])}</span>'
                    f'<span>{eur0(v)}</span></span>')
            rows += f'<div class="wf-row two"><span class="wf-l">{label}</span><div class="wf-track two">{bars}</div>{vals}</div>'
        else:
            bars = bar(a, b, "#CFCFCF" if cost else EXPECTED)
            rows += (f'<div class="wf-row"><span class="wf-l">{label}</span><div class="wf-track">{bars}</div>'
                     f'<span class="wf-v{bold}">{eur0(v)}</span></div>')
    key = (f'<div class="wf-key"><i style="background:{EXPECTED}"></i>plan<i style="background:{REALISED}"></i>at clearing prices</div>'
           if plan else "")
    return f'<div class="tile"><div class="tl wf-tl"><span>Revenue − costs = net profit</span>{key}</div>{rows}</div>'


def tile_pricestrip(rows, foot=""):
    """B: our average buy and sell price (weighted by MWh) on the day's price range (cheapest to dearest 15 min).
    rows: (name, prices, avg buy, avg sell, colour) - plan (forecast prices) and/or settlement (actual prices),
    drawn on one scale so they can be compared."""
    lo = min(float(r[1].min()) for r in rows)
    hi = max(float(r[1].max()) for r in rows)
    pos = lambda v: min(max((v - lo) / (hi - lo) * 100 if hi > lo else 50, 0), 100)
    fmt = lambda v: "–" if v is None or np.isnan(v) else f"€{v:,.0f}"
    html = '<div class="ps-row head"><span class="ps-name"></span><span class="ps-axis"></span><span class="ps-v">buy</span><span class="ps-v">sell</span></div>'
    for name, prices, buy, sell, colour in rows:
        r0, r1 = pos(float(prices.min())), pos(float(prices.max()))
        marks = "".join(f'<div class="ps-mark{" sell" if k else ""}" style="left:{pos(v):.1f}%;background:{colour}"></div>'
                        for k, v in enumerate((buy, sell)) if v is not None and not np.isnan(v))
        html += (f'<div class="ps-row"><span class="ps-name">{name}</span><div class="ps">'
                 f'<div class="ps-track" style="left:{r0:.1f}%;width:{max(r1 - r0, 0.4):.1f}%" '
                 f'title="cheapest 15 min €{prices.min():,.0f}, dearest 15 min €{prices.max():,.0f}"></div>{marks}</div>'
                 f'<span class="ps-v">{fmt(buy)}</span><span class="ps-v b">{fmt(sell)}</span></div>')
    return (f'<div class="tile" title="Average buy / sell price: the price of each quarter-hour we charged / '
            f'discharged in, weighted by the MWh traded in it. The bar runs from the cheapest to the dearest '
            f'15 min of the day."><div class="tl">Average buy and sell price, on the day&#39;s price range</div>'
            f'{html}{f'<div class="ps-foot">{foot}</div>' if foot else ""}</div>')


def compare_rows(N, prices, diff=None):
    """The short table both panes share, row for row: expected (plan) or realised (settlement).
    diff: the expected numbers, to add a "vs plan" column."""
    def row(label, key, neg=False, cls=""):
        v = -N[key] if neg else N[key]
        cells = [eur0(v)]
        if diff is not None:
            cells.append(eur0(v - (-diff[key] if neg else diff[key]), sign=True))
        return label, cells, cls

    rng = f"€{prices.min():,.0f} – €{prices.max():,.0f}"
    return [("MONEY (€)", [], "h"),
            row("Net profit", "net", cls="total"),
            row(tip("Revenue", "energy sold × price"), "revenue"),
            row(tip("Energy cost", "energy bought × price"), "cost", neg=True),
            row(tip("Degradation", "full cycles × degradation cost per cycle"), "degradation", neg=True),
            ("PRICES (€/MWh)", [], "h"),
            row(tip("Average sell price", "price weighted by energy discharged"), "avg_sell"),
            row(tip("Average buy price", "price weighted by energy charged"), "avg_buy"),
            row(tip("Average price spread", "average sell price − average buy price"), "spread"),
            ("Day's low – high", [rng] + ([""] if diff is not None else []), "")]


def cash_chart(d, lines, title, key):
    """Cumulative cashflow lines, € axis, grey below zero. lines: (Series, colour, name), drawn in order."""
    chart_header(title, [(n, c, "line") for _, c, n in lines] if len(lines) > 1 else None)
    fig = base_fig(160, *day_range(d))
    shade_below_zero(fig, [s.to_numpy() for s, _, _ in lines])
    for s, colour, name in lines:
        fig.add_trace(go.Scatter(x=xs(s.index), y=s.to_numpy(), name=name,
                                 line=dict(color=colour, width=LINE_W, shape="hv"), hovertemplate="€%{y:,.0f}"))
    fig.update_yaxes(tickprefix="€", tickformat=",.0f")
    show_fig(fig, key)


def expected_bt(s):
    """A schedule in the shape the backtest result functions take: the plan valued at forecast prices."""
    pd_f, frames = sched_frames(s)
    d = date.fromisoformat(s["delivery"])
    return {"days": [d], "P": model_params(s["params"]), "pf": {m: {d: frames[m]} for m in s["models"]}}


def settled_bt(s):
    """A settled schedule in the shape of a backtest with one forecast day: realised = the locked schedule at
    actual prices, perfect foresight = the model re-run on actual prices, optimum = LP on actual prices."""
    pd_f, frames = sched_frames(s)
    d = date.fromisoformat(s["delivery"])
    act = actual_day(d)
    P = model_params(s["params"])
    items = tuple(sorted(P.items()))
    pf = {m: {d: run_model(m, act, items)} for m in s["models"]}
    return {"days": [d], "P": P, "pf": pf,
            "opt": pf["LP"] if "LP" in pf else {d: run_model("LP", act, items)},
            "fc_days": {d: (pd.Timestamp(s["fetched_at"]).tz_convert(TIMEZONE), pd_f)},
            "fc": {m: {d: {"schedule": frames[m], "realised": value_schedule(frames[m], act, P)}}
                   for m in s["models"]}}


PRICES_DUE_HOUR = 14  # SDAC results ~12:45 CET; on ENTSO-E around 13:00 CET = 14:00 Bulgarian time
RECHECK_MINUTES = 5


@st.fragment(run_every=30)
def countdown(d):
    """Awaiting prices: time left until ENTSO-E publishes the day's prices. Once they are due, the price
    cache is re-checked every few minutes; when the prices are in, the whole page reruns (Settlement ready)."""
    now = pd.Timestamp.now(tz=TIMEZONE)
    due = pd.Timestamp(d, tz=TIMEZONE) - pd.DateOffset(days=1) + pd.Timedelta(hours=PRICES_DUE_HOUR)
    if now < due:
        left = due - now
        h, mins = divmod(int(left.total_seconds() // 60) + 1, 60)
        big = f"{h} h {mins:02d} min" if h else f"{mins} min"
        sub = (f"until ENTSO-E publishes the prices for {d:%d.%m.%Y} "
               f"(expected {due:%d.%m.%Y} at {due:%H:%M}, after the auction)")
    else:
        last = ss.get("prices_checked_at")
        if last is None or now - last >= pd.Timedelta(minutes=RECHECK_MINUTES):
            ss.prices_checked_at = now
            ss.refresh_token += 1  # new cache key: fetch from ENTSO-E again
            st.rerun(scope="app")
        big = "Prices due"
        sub = (f"Expected at {due:%H:%M} but not on ENTSO-E yet. Checking every {RECHECK_MINUTES} minutes, "
               f"last at {last:%H:%M}.")
    st.html(f'<div class="countdown"><div class="cd-lbl"><span class="pulse"></span>Awaiting prices</div>'
            f'<div class="cd-big">{big}</div><div class="cd-bar"><i></i></div>'
            f'<div class="muted">{sub}</div></div>')


def settlement(s):
    """After delivery: did the locked schedule make what it promised, how close to the optimum, and why not."""
    st.html('<div class="pane-head">MARKET RESULT</div>')
    status = schedule_status(s) if s else None
    if status != "Cleared":
        if s is None:
            text = "Lock in a schedule. Its market result can be shown once ENTSO-E publishes the day's clearing prices."
        elif status == "Awaiting prices":
            with st.container(key="settlewait"):
                countdown(date.fromisoformat(s["delivery"]))
            return
        else:
            text = "Clearing prices are published. Show the market result to see how the locked schedule did at them."
        with st.container(key="settlewait"):
            st.html(f'<div class="muted" style="text-align:center">{text}</div>')
            if status == "Prices published":
                c = st.columns([1, 1, 1])[1]
                c.button("Show market result", type="primary", key="run_settlement", width="stretch",
                         on_click=run_settlement, args=(sched_id(s),))
        return
    m = main_model(s)
    bt = settled_bt(s)
    d = bt["days"][0]
    pd_f, act = bt["fc_days"][d][1], actual_day(d)
    F = fc_totals(bt, m, [d])
    E = pf_totals(expected_bt(s), m)
    col = MODELS[m]["colour"]
    with st.container(key="resultsbody"):
        R = F["real"]
        strip = [("Plan", pd_f, E["avg_buy"], E["avg_sell"], EXPECTED),
                 ("Cleared", act, R["avg_buy"], R["avg_sell"], REALISED)]
        st.html(f'<div class="tiles da">{tile_waterfall(R, waterfall_scale(E, R), plan=E)}'
                f'{tile_pricestrip(strip, "")}</div>')
        st.html(table(["Market result", "At clearing prices", "vs plan"], compare_rows(R, act, diff=E)))
        c = st.columns([0.03, 1, 0.03])[1]
        with c:
            chart_header("Forecast vs cleared price (€/MWh)", [("Forecast", "#8A8A8A", "dash"), ("Cleared", PRICE, "line")])
            fig = base_fig(160, *day_range(d))
            for series, colour, dash, w in [(pd_f, "#8A8A8A", DASH, 1.25), (act, PRICE, "solid", 1.5)]:
                fig.add_trace(go.Scatter(x=xs(series.index), y=series.to_numpy(),
                                         line=dict(color=colour, width=w, dash=dash, shape="hv"),
                                         hovertemplate="€%{y:.2f}"))
            show_fig(fig, "st_price")
            # same height as the "Fetched at" slider row on the left, so the charts below stay side by side
            st.html(f'<div class="fetchnote">Schedule built on the forecast fetched '
                    f'{bt["fc_days"][d][0]:%d.%m %H:%M}</div>')
            cash_chart(d, [(bt["fc"][m][d]["schedule"]["cashflow_in_period_eur"].cumsum(), EXPECTED, "Expected"),
                           (bt["fc"][m][d]["realised"]["cashflow_in_period_eur"].cumsum(), REALISED, "At clearing prices")],
                       "Cumulative profit (€)", "st_cash")


# ===================================================================== main
if mode == "Day ahead":
    day_ahead()
else:
    backtest()
