import pandas as pd
import numpy as np
import pulp

# Linear optimization (PULP) Model, Single day

def simulate_day_linear_programming_optimization(pd_qh_prices, BESS_POWER_MW, BESS_DESIGN_CAPACITY_MWh, BESS_ROUND_TRIP_EFFICIENCY,
 BESS_SOC_MIN, BESS_SOC_MAX, bess_soc_initial_MWh, DEGRADATION_COST_CYCLE_EUR,
 CYCLE_BUDGET_PER_DAY, PERIOD_HOUR_VALUE_h):

    # 1. Set up
    arr_price_eur = pd_qh_prices.to_numpy()
    BESS_SOC_MIN_MWh = BESS_SOC_MIN * BESS_DESIGN_CAPACITY_MWh
    BESS_SOC_MAX_MWh = BESS_SOC_MAX * BESS_DESIGN_CAPACITY_MWh
    EFFICIENCY_IN = BESS_ROUND_TRIP_EFFICIENCY ** 0.5
    EFFICIENCY_OUT = BESS_ROUND_TRIP_EFFICIENCY ** 0.5
    THROUGHPUT_PER_CYCLE_MWh = 2 * BESS_DESIGN_CAPACITY_MWh
    periods = range(len(pd_qh_prices))
    prob = pulp.LpProblem("pulp_maximize_bess_margin", pulp.LpMaximize)

    # 2. Decision variables
    bess_soc_current = prob.add_variable_dicts("Current_SOC", periods, lowBound = BESS_SOC_MIN_MWh, upBound = BESS_SOC_MAX_MWh)
    charge_amount_MWh = prob.add_variable_dicts("Charge_Amount", periods, lowBound = 0, upBound = BESS_POWER_MW * PERIOD_HOUR_VALUE_h)
    discharge_amount_MWh = prob.add_variable_dicts("Discharge_Amount", periods, lowBound = 0, upBound = BESS_POWER_MW * PERIOD_HOUR_VALUE_h)

    # 3. Goals
    def degradation_cost_period_eur(t):
       return (charge_amount_MWh[t] + discharge_amount_MWh[t])/THROUGHPUT_PER_CYCLE_MWh*DEGRADATION_COST_CYCLE_EUR

    prob += pulp.lpSum(-charge_amount_MWh[t]/EFFICIENCY_IN*arr_price_eur[t] + 
    discharge_amount_MWh[t]*EFFICIENCY_OUT*arr_price_eur[t] - degradation_cost_period_eur(t) for t in periods)

    # 4. Constraints
    for t in periods:
       if t == 0:
          prob += bess_soc_current[t] == bess_soc_initial_MWh + charge_amount_MWh[t] - discharge_amount_MWh [t], f"soc_balance_{t}" #gives name at each t, soc_balance_0, soc_balance_1 and so on
       else:
          prob += bess_soc_current[t] == bess_soc_current[t-1] + charge_amount_MWh[t] - discharge_amount_MWh[t], f"soc_balance_{t}"

    prob += pulp.lpSum(charge_amount_MWh[t]+discharge_amount_MWh[t] for t in periods) <= CYCLE_BUDGET_PER_DAY*THROUGHPUT_PER_CYCLE_MWh, "cycle_budget"

    # 5. Solver
    stats = prob.solve(pulp.HiGHS(msg=False))
    print(stats.status_str)
    print(pulp.value(prob.objective))

    # 6. Summarize results
    arr_charge_MWh = np.array([charge_amount_MWh[t].varValue for t in periods])
    arr_discharge_MWh = np.array([discharge_amount_MWh[t].varValue for t in periods])
    arr_current_soc_MWh = np.array([bess_soc_current[t].varValue for t in periods])
    arr_cashflow_EUR = np.array([-arr_charge_MWh[t]/EFFICIENCY_IN*arr_price_eur[t] + 
    arr_discharge_MWh[t]*EFFICIENCY_OUT*arr_price_eur[t] - (arr_charge_MWh[t] + arr_discharge_MWh[t]) / THROUGHPUT_PER_CYCLE_MWh * DEGRADATION_COST_CYCLE_EUR for t in periods])

    df_bess_LP_model_output = pd.DataFrame(
          {
                "price_eur": arr_price_eur,
                "charge_MWh": arr_charge_MWh,
                "discharge_MWh": arr_discharge_MWh,
                "soc_in_period_MWh": arr_current_soc_MWh,
                "cashflow_in_period_eur": arr_cashflow_EUR,
          },
          index = pd_qh_prices.index,
          )

    return df_bess_LP_model_output

# Greedy heuristic model - 24 hours

def simulate_day_greedy_heuristic(pd_qh_prices, BESS_POWER_MW, BESS_DESIGN_CAPACITY_MWh, BESS_ROUND_TRIP_EFFICIENCY,
 BESS_SOC_MIN, BESS_SOC_MAX, bess_soc_initial_MWh, DEGRADATION_COST_CYCLE_EUR,
 CYCLE_BUDGET_PER_DAY, PERIOD_HOUR_VALUE_h):

    # 1. Create arrays

    arr_price_eur = pd_qh_prices.to_numpy()
    n = len(arr_price_eur)
    arr_current_soc_MWh = np.zeros(n)

    # define throughput
    pair_throughput_MWh = BESS_POWER_MW * PERIOD_HOUR_VALUE_h * 2

    #define battery charge increment
    step_battery_MWh = BESS_POWER_MW * PERIOD_HOUR_VALUE_h 

    #define efficiency in and out in terms of round trip efficiency
    EFFICIENCY_IN = BESS_ROUND_TRIP_EFFICIENCY ** 0.5
    EFFICIENCY_OUT = BESS_ROUND_TRIP_EFFICIENCY ** 0.5

    arr_charge_MWh = np.zeros(n)
    arr_discharge_MWh = np.zeros(n)
    arr_cashflow_EUR = np.zeros(n)

    # 2. Create charge - discharge pairs

    # Create list that will store each pairs charge discharge hours and the margin
    list_c_dc_pairs_margin = []
    pair_degradation_cost_eur = pair_throughput_MWh / ( 2 * BESS_DESIGN_CAPACITY_MWh ) * DEGRADATION_COST_CYCLE_EUR

    # Outer loop - runs the inner for every period from 0 to 94. Last period ignored because it cannot be a discharge period
    for charge_period in range(0, (len(arr_price_eur)-1)):

        # Inner loop - for the respective outer loop period, calculate the margin for every possible discharge event, then store in the list
        # Runs for every possible discharge period after the charge period
        for discharge_period in range((charge_period+1), len(arr_price_eur)):

            # Create/set inner loop variables
            margin= 0

            # Calculate the margin for the current charge discharge pair
            margin = -(BESS_POWER_MW * PERIOD_HOUR_VALUE_h * arr_price_eur[charge_period]/EFFICIENCY_IN) + (BESS_POWER_MW * PERIOD_HOUR_VALUE_h * EFFICIENCY_OUT *arr_price_eur[discharge_period]) - pair_degradation_cost_eur

            # Store the current charge discharge pair periods and margin in a tuple
            tuple_charge_discharge_margin = (charge_period, discharge_period, margin)

            # Append the current charge discharge pair period and margin tuple to the big list
            list_c_dc_pairs_margin.append(tuple_charge_discharge_margin)

    # Convert list to dataframe
    df_c_dc_pairs_margin = pd.DataFrame(list_c_dc_pairs_margin, columns = ["charge_period", "discharge_period", "margin"])

    # 3. Rank and schedule pairs

    # Filter to only pairs with margin above zero
    df_c_dc_pairs_margin_filtered = df_c_dc_pairs_margin[df_c_dc_pairs_margin["margin"] > 0]

    # Rank pairs in descending order
    df_c_dc_pairs_margin_sorted = df_c_dc_pairs_margin_filtered.sort_values("margin", ascending = False)

    # Add new column to keep track of scheduled pairs Bool
    df_c_dc_pairs_margin_sorted["Scheduled"] = False

    # Set up initial variables
    arr_current_soc_MWh[:] = bess_soc_initial_MWh
    arr_period_scheduled =  np.zeros(n, dtype=bool)
    BESS_SOC_MIN_MWh = BESS_SOC_MIN * BESS_DESIGN_CAPACITY_MWh
    BESS_SOC_MAX_MWh = BESS_SOC_MAX * BESS_DESIGN_CAPACITY_MWh
    cycle_budget_max_MWh = CYCLE_BUDGET_PER_DAY * BESS_DESIGN_CAPACITY_MWh * 2
    cycle_budget_accumulated_MWh = 0

    # For every pair (row) in dataframe df_c_dc_pairs_margin_sorted, execute...
    # Outer loop - execute for every pair if charge and discharge periods are not taken
    for pair in range(len(df_c_dc_pairs_margin_sorted)):

        charge_period = df_c_dc_pairs_margin_sorted.iloc[pair]["charge_period"]
        discharge_period = df_c_dc_pairs_margin_sorted.iloc[pair]["discharge_period"]
        margin = df_c_dc_pairs_margin_sorted.iloc[pair]["margin"]

        if not arr_period_scheduled[charge_period] and not arr_period_scheduled[discharge_period]:

            soc_flagged = False
            cycle_max_exceeded = False

            # Inner loop 1: Check if SOC will exceed limits in any period if we execute
            for period in range (charge_period, (discharge_period)):

                if (arr_current_soc_MWh[period]+ BESS_POWER_MW * PERIOD_HOUR_VALUE_h) <= BESS_SOC_MAX_MWh:
                    continue    
                else:
                    soc_flagged = True

            #Check if cycle budget gets exceeded
            if cycle_budget_accumulated_MWh + pair_throughput_MWh > cycle_budget_max_MWh:
                cycle_max_exceeded = True

            #execute if SOC and cycle budget are within bounds
            if not soc_flagged and not cycle_max_exceeded:

                # Inner Loop 2: Execute only if soc_flagged not true
                for period in range (charge_period, discharge_period):
                    # Add to SOC
                    arr_current_soc_MWh[period] = arr_current_soc_MWh[period]+ BESS_POWER_MW * PERIOD_HOUR_VALUE_h

                # add to cycle budget acc
                cycle_budget_accumulated_MWh = cycle_budget_accumulated_MWh + pair_throughput_MWh

                # Mark charge discharge pairs as scheduled
                arr_period_scheduled[charge_period] = True;
                arr_period_scheduled[discharge_period] = True;

                # Enter the charge/discharge amount in the charge/discharge arrays
                arr_charge_MWh[charge_period] = BESS_POWER_MW * PERIOD_HOUR_VALUE_h
                arr_discharge_MWh[discharge_period] =  BESS_POWER_MW * PERIOD_HOUR_VALUE_h
            
                # Enter the cashflow value for the charge and discharge periods
                arr_cashflow_EUR[charge_period] = -(BESS_POWER_MW * PERIOD_HOUR_VALUE_h / EFFICIENCY_IN * arr_price_eur[charge_period]) - pair_degradation_cost_eur / 2
                arr_cashflow_EUR[discharge_period] = (BESS_POWER_MW * PERIOD_HOUR_VALUE_h * EFFICIENCY_OUT * arr_price_eur[discharge_period]) - pair_degradation_cost_eur / 2
                
                #Mark pair as scheduled in the c dc pairs margin sorted DataFrame
                df_c_dc_pairs_margin_sorted.loc[df_c_dc_pairs_margin_sorted.index[pair], "Scheduled"] = True;

    # 4 Filter dataframe to only scheduled pairs
    df_c_dc_pairs_margin_scheduled = df_c_dc_pairs_margin_sorted[df_c_dc_pairs_margin_sorted["Scheduled"] == True]

    # 5. Summarize results

    df_bess_greedy_heuristic_model_output = pd.DataFrame(
        {
            "price_eur": arr_price_eur,
            "charge_MWh": arr_charge_MWh,
            "discharge_MWh": arr_discharge_MWh,
            "soc_in_period_MWh": arr_current_soc_MWh,
            "cashflow_in_period_eur": arr_cashflow_EUR,
        },
        index = pd_qh_prices.index,
        )
    
    return df_bess_greedy_heuristic_model_output