"""Result numbers for the dashboard, computed from the models' standard output DataFrame
(price_eur, charge_MWh, discharge_MWh, soc_in_period_MWh, cashflow_in_period_eur).

These definitions are MODELLING CHOICES - to be checked by the user.
charge_MWh / discharge_MWh are battery-side energy (as in both models).
"""

import numpy as np
import pandas as pd


def efficiencies(params):
    eff = params["BESS_ROUND_TRIP_EFFICIENCY"] ** 0.5
    return eff, eff  # in, out (same split as in the models)


def value_schedule(df_schedule, pd_prices, params):
    """Cash flow of a FIXED schedule at other prices (e.g. a forecast-based schedule at actual prices).
    Same cash-flow formula as the models: buy charge/eff_in at the price, sell discharge*eff_out at the price,
    degradation per MWh of battery-side throughput."""
    eff_in, eff_out = efficiencies(params)
    prices = pd_prices.to_numpy()
    charge = df_schedule["charge_MWh"].to_numpy()
    discharge = df_schedule["discharge_MWh"].to_numpy()
    throughput_per_cycle = 2 * params["BESS_DESIGN_CAPACITY_MWh"]
    cashflow = (-charge / eff_in * prices + discharge * eff_out * prices
                - (charge + discharge) / throughput_per_cycle * params["DEGRADATION_COST_CYCLE_EUR"])
    df = df_schedule.copy()
    df["price_eur"] = prices
    df["cashflow_in_period_eur"] = cashflow
    return df


def day_numbers(df, params):
    """Totals for one day of one model."""
    eff_in, eff_out = efficiencies(params)
    price = df["price_eur"].to_numpy()
    charge = df["charge_MWh"].to_numpy()
    discharge = df["discharge_MWh"].to_numpy()
    active = (charge > 1e-6) | (discharge > 1e-6)
    return {
        "net": df["cashflow_in_period_eur"].sum(),
        "revenue": (discharge * eff_out * price).sum(),
        "cost": (charge / eff_in * price).sum(),
        "degradation": (charge.sum() + discharge.sum()) / (2 * params["BESS_DESIGN_CAPACITY_MWh"]) * params["DEGRADATION_COST_CYCLE_EUR"],
        "charged": charge.sum(),
        "discharged": discharge.sum(),
        "buy_value": (price * charge).sum(),      # for the energy-weighted average buy price
        "sell_value": (price * discharge).sum(),  # for the energy-weighted average sell price
        "active_hours": active.sum() * params["PERIOD_HOUR_VALUE_h"],
    }


def period_numbers(list_day_numbers, list_days, params):
    """Totals over a period from the per-day totals. Returns a dict of the rows in the results table."""
    if not list_day_numbers:
        return None
    s = {k: sum(d[k] for d in list_day_numbers) for k in list_day_numbers[0]}
    n_days = len(list_day_numbers)
    nets = [d["net"] for d in list_day_numbers]
    cycles = (s["charged"] + s["discharged"]) / (2 * params["BESS_DESIGN_CAPACITY_MWh"])
    buy = s["buy_value"] / s["charged"] if s["charged"] > 1e-9 else np.nan
    sell = s["sell_value"] / s["discharged"] if s["discharged"] > 1e-9 else np.nan
    return {
        "net": s["net"],
        "revenue": s["revenue"],
        "cost": s["cost"],
        "degradation": s["degradation"],
        "avg_per_day": s["net"] / n_days,
        "best_day": (max(nets), list_days[int(np.argmax(nets))]),
        "worst_day": (min(nets), list_days[int(np.argmin(nets))]),
        "charged": s["charged"],
        "discharged": s["discharged"],
        "cycles": cycles,
        "cycles_per_day": cycles / n_days,
        "active_hours": s["active_hours"],
        "avg_buy": buy,
        "avg_sell": sell,
        "spread": sell - buy,
        "per_mwh_discharged": s["net"] / s["discharged"] if s["discharged"] > 1e-9 else np.nan,
        "per_cycle": s["net"] / cycles if cycles > 1e-9 else np.nan,
        "per_mw_day": s["net"] / params["BESS_POWER_MW"] / n_days,
        "n_days": n_days,
    }
