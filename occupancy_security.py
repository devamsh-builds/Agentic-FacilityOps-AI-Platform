"""Step 2 & 3 (Milestone 3) - Occupancy & Security Intelligence:
Space utilization, overcrowding detection, occupancy heatmaps,
occupancy forecasting (>= 80% accuracy), and security event analytics."""
import numpy as np
import pandas as pd
from occupancy_security_data import ZONE_CAPACITY


def _total_hourly_occupancy(occ_df):
    return (
        occ_df.groupby("timestamp")["occupancy_count"]
        .sum()
        .sort_index()
        .reset_index()
    )


def occupancy_kpis(occ_df, sec_df):
    total_cap = sum(ZONE_CAPACITY.values())
    tot = _total_hourly_occupancy(occ_df)
    occ_hours = tot[tot["timestamp"].dt.hour.between(8, 18) & (tot["timestamp"].dt.dayofweek < 5)]
    avg_rate = round(float(100 * occ_hours["occupancy_count"].mean() / total_cap), 1) if len(occ_hours) else 0.0
    peak_count = int(tot["occupancy_count"].max()) if len(tot) else 0

    df_cap = occ_df.copy()
    df_cap["capacity"] = df_cap["zone"].map(ZONE_CAPACITY)
    overcrowding = int((df_cap["occupancy_count"] > df_cap["capacity"]).sum())

    visitors = int((sec_df["event_type"] == "Visitor Check-In").sum())
    unauth = int(sec_df["event_type"].isin(["Unauthorized Access Attempt", "After-Hours Door Forced"]).sum())
    high_sec = int(sec_df["severity"].isin(["High", "Critical"]).sum())

    return {
        "avg_occupancy_rate_pct": avg_rate,
        "peak_occupancy": peak_count,
        "total_capacity": total_cap,
        "overcrowding_events": overcrowding,
        "active_visitors": visitors,
        "security_events": int(len(sec_df)),
        "unauthorized_access": unauth,
        "high_severity_alerts": high_sec,
    }


def zone_utilization(occ_df):
    df = occ_df.copy()
    df["capacity"] = df["zone"].map(ZONE_CAPACITY)
    df["overcrowded"] = df["occupancy_count"] > df["capacity"]
    work = df[df["timestamp"].dt.hour.between(8, 18) & (df["timestamp"].dt.dayofweek < 5)]
    if work.empty:
        work = df

    grp = work.groupby("zone").agg(
        avg_occupancy=("occupancy_count", "mean"),
        peak_occupancy=("occupancy_count", "max"),
        capacity=("capacity", "first"),
        overcrowding_events=("overcrowded", "sum"),
    )
    grp["utilization_pct"] = (100 * grp["avg_occupancy"] / grp["capacity"]).round(1)
    grp["avg_occupancy"] = grp["avg_occupancy"].round(0).astype(int)
    return grp.sort_values("utilization_pct", ascending=False).reset_index()


def occupancy_heatmap_data(occ_df):
    df = occ_df.copy()
    df["hour"] = df["timestamp"].dt.hour
    df["capacity"] = df["zone"].map(ZONE_CAPACITY)
    df["util_pct"] = 100 * df["occupancy_count"] / df["capacity"]
    hm = df.groupby(["zone", "hour"])["util_pct"].mean().round(1).reset_index()
    return hm


def overcrowding_events(occ_df):
    df = occ_df.copy()
    df["capacity"] = df["zone"].map(ZONE_CAPACITY)
    over = df[df["occupancy_count"] > df["capacity"]].copy()
    over["excess_people"] = over["occupancy_count"] - over["capacity"]
    return over.sort_values("timestamp", ascending=False)[
        ["timestamp", "zone", "occupancy_count", "capacity", "excess_people"]
    ].reset_index(drop=True)


def _forecast_occ_from(history_tot, hours):
    prof = history_tot.groupby(
        [history_tot["timestamp"].dt.dayofweek, history_tot["timestamp"].dt.hour]
    )["occupancy_count"].median()
    idx = pd.date_range(history_tot["timestamp"].max() + pd.Timedelta(hours=1), periods=hours, freq="h")
    vals = [prof.get((t.dayofweek, t.hour), prof.mean()) for t in idx]
    return pd.Series(np.round(vals, 0), index=idx, name="forecast_occupancy")


def forecast_occupancy(occ_df, days=7):
    tot = _total_hourly_occupancy(occ_df)
    return _forecast_occ_from(tot, days * 24)


def occupancy_forecast_accuracy(occ_df, holdout_days=7):
    """Back-test occupancy forecast on last N days; returns accuracy % (100 - wMAPE)."""
    tot = _total_hourly_occupancy(occ_df)
    cut = tot["timestamp"].max() - pd.Timedelta(days=holdout_days)
    train = tot[tot["timestamp"] <= cut]
    test = tot[tot["timestamp"] > cut].set_index("timestamp")["occupancy_count"]
    pred = _forecast_occ_from(train, len(test)).reindex(test.index)
    wmape = float((pred - test).abs().sum() / max(1.0, test.sum()) * 100)
    accuracy = round(max(0.0, 100.0 - wmape), 1)
    return accuracy


def security_breakdown(sec_df):
    return sec_df["event_type"].value_counts().rename_axis("event_type").reset_index(name="count")


def occupancy_security_recommendations(occ_df, sec_df):
    recs = []
    over = overcrowding_events(occ_df)
    if len(over):
        top_zone = over["zone"].value_counts().idxmax()
        recs.append({
            "priority": "High",
            "category": f"Overcrowding: {top_zone}",
            "finding": f"{len(over)} overcrowding events detected (most frequent in {top_zone}).",
            "action": "Reallocate overflow meetings/staff to underutilized zones and enable capacity alerts.",
        })

    unauth = sec_df[sec_df["event_type"].isin(["Unauthorized Access Attempt", "After-Hours Door Forced"])]
    if len(unauth):
        recs.append({
            "priority": "High",
            "category": "Access Control Breach Risk",
            "finding": f"{len(unauth)} high-severity unauthorized access / forced-door events recorded.",
            "action": "Review CCTV clips around event timestamps, revoke stale badges, and dispatch security patrol.",
        })

    tail = sec_df[sec_df["event_type"] == "Tailgating Detected"]
    if len(tail):
        recs.append({
            "priority": "Medium",
            "category": "Tailgating Prevention",
            "finding": f"{len(tail)} tailgating incidents detected at badge-controlled doors.",
            "action": "Enable anti-tailgating turnstile alerts and remind staff of single-badge entry policy.",
        })

    zu = zone_utilization(occ_df)
    low_zones = zu[zu["utilization_pct"] < 40]
    if len(low_zones):
        znames = ", ".join(low_zones["zone"].tolist())
        recs.append({
            "priority": "Low",
            "category": "Space Optimization",
            "finding": f"Low average utilization (<40%) in {znames}.",
            "action": "Consolidate off-peak HVAC/lighting zones or repurpose underused space.",
        })
    return recs
