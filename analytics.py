"""Step 2 - ANALYTICS and RECOMMENDATIONS (all explainable, no black box)."""
import numpy as np
import pandas as pd

TARIFF = 0.12      # currency units per kWh (change to your tariff)
CO2_FACTOR = 0.4   # kg CO2 per kWh


def kpis(d, tariff=TARIFF):
    total = d.electricity_usage.sum()
    wasted = d.excess_kwh.sum()
    return {"total_kwh": round(total, 1), "cost": round(total * tariff, 2),
            "wasted_kwh": round(wasted, 1), "wasted_cost": round(wasted * tariff, 2),
            "efficiency_score": round(100 * (1 - wasted / total), 1),
            "carbon_kg": round(total * CO2_FACTOR, 1), "water_litres": round(d.water_usage.sum()),
            "anomalies": int(d.flagged.sum()), "peak_kwh": round(d.electricity_usage.max(), 1)}


def breakdown(d):
    s = d[["hvac_kwh", "lighting_kwh", "equipment_kwh", "other_kwh"]].sum()
    s.index = ["HVAC", "Lighting", "Equipment", "Other"]
    return (100 * s / s.sum()).round(1)


def peak_hours(d, top=3):
    return d.groupby(d.timestamp.dt.hour).electricity_usage.mean().nlargest(top).round(1)


def daily_usage(d):
    return d.set_index("timestamp").electricity_usage.resample("D").sum().round(1)


def _forecast_from(history, hours):
    clean = history[~history.flagged]
    prof = clean.groupby([clean.timestamp.dt.dayofweek, clean.timestamp.dt.hour]).electricity_usage.median()
    idx = pd.date_range(history.timestamp.max() + pd.Timedelta(hours=1), periods=hours, freq="h")
    vals = [prof.get((t.dayofweek, t.hour), prof.mean()) for t in idx]
    return pd.Series(vals, index=idx, name="forecast_kwh").round(2)


def forecast(d, days=7):
    return _forecast_from(d, days * 24)


def forecast_mape(d, holdout_days=7):
    """Back-test: forecast the last N days using only earlier data."""
    cut = d.timestamp.max() - pd.Timedelta(days=holdout_days)
    train, test = d[d.timestamp <= cut], d[d.timestamp > cut].set_index("timestamp").electricity_usage
    f = _forecast_from(train, len(test)).reindex(test.index)
    return round(float((abs(f - test) / test).mean() * 100), 1)


def recommendations(d):
    recs = []
    off = d[d.flagged & ((d.hour < 8) | (d.hour >= 19) | (d.dow >= 5))]
    for reason, action in [("HVAC abnormal", "Schedule automatic HVAC shutdown after 19:00 and on weekends; check the BMS schedule."),
                           ("Lighting abnormal", "Add occupancy/timer-based lighting control for after-hours zones.")]:
        x = off[off.reason == reason]
        if len(x):
            recs.append({"priority": "High", "category": reason, "finding": f"{len(x)} after-hours events, ~{x.excess_kwh.sum():.0f} kWh wasted.",
                         "action": action, "kwh_saved": round(x.excess_kwh.sum(), 1)})
    spikes = d[d.flagged & (d.reason == "Equipment power spike")]
    if len(spikes):
        recs.append({"priority": "Medium", "category": "Equipment", "finding": f"{len(spikes)} sudden equipment power spikes (up to {spikes.equipment_kwh.max():.0f} kWh/h).",
                     "action": "Inspect equipment on the spike timestamps; stagger start-ups to cut peak demand.", "kwh_saved": round(spikes.excess_kwh.sum(), 1)})
    leaks = d[d.flagged & (d.reason == "Possible water leak")]
    if len(leaks):
        recs.append({"priority": "High", "category": "Water", "finding": f"{len(leaks)} abnormal water-flow readings.",
                     "action": "Check for leaks or running taps at those times; add flow-alert thresholds.", "kwh_saved": 0})
    ph = peak_hours(d, 1)
    recs.append({"priority": "Low", "category": "Peak demand", "finding": f"Average demand peaks at {ph.index[0]:02d}:00 ({ph.iloc[0]} kWh).",
                 "action": "Shift non-critical loads (pumps, charging, pre-cooling) away from the peak hour.", "kwh_saved": 0})
    hv = breakdown(d)["HVAC"]
    if hv > 40:
        recs.append({"priority": "Medium", "category": "HVAC efficiency", "finding": f"HVAC is {hv}% of total consumption.",
                     "action": "Raise cooling setpoint by 1 degC and review maintenance of chillers and filters.", "kwh_saved": 0})
    return recs
