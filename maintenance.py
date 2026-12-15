"""Step 2 & 3 (Milestone 2) - Predictive Maintenance:
Equipment health scoring, ML anomaly detection on asset telemetry,
failure risk prediction, maintenance scheduling, and recommendations."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def _classify_condition(score):
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 50:
        return "Warning"
    return "Critical"


def score_assets(assets_df, telemetry_df, contamination=0.06, seed=42):
    """Compute per-asset health scores (0-100), failure risk, RUL days, and flag abnormal telemetry."""
    telem = telemetry_df.sort_values(["asset_id", "timestamp"]).copy()
    telem["anom_flagged"] = False
    telem["anom_score"] = 0.0

    rows = []
    latest_ts = telem["timestamp"].max()

    for _, asset in assets_df.iterrows():
        aid = asset["asset_id"]
        sub = telem[telem["asset_id"] == aid]
        if sub.empty:
            continue

        # Robust per-asset baseline (first half) vs recent (last 20%)
        n = len(sub)
        half = max(1, n // 2)
        recent_n = max(4, n // 5)
        base = sub.iloc[:half]
        rec = sub.iloc[-recent_n:]

        # Isolation Forest on standardized sensor residuals
        feats = sub[["temperature_c", "vibration_mm_s", "power_kw", "fault_count"]].astype(float)
        med = base[["temperature_c", "vibration_mm_s", "power_kw", "fault_count"]].median()
        mad = (base[["temperature_c", "vibration_mm_s", "power_kw", "fault_count"]] - med).abs().median() + 1e-6
        z = (feats - med) / (1.4826 * mad)

        iso = IsolationForest(n_estimators=150, contamination=contamination, random_state=seed)
        preds = iso.fit_predict(z) == -1
        scores = -iso.score_samples(z)
        telem.loc[sub.index, "anom_flagged"] = preds
        telem.loc[sub.index, "anom_score"] = np.round(scores, 3)

        temp_delta = max(0.0, float(rec["temperature_c"].mean() - base["temperature_c"].mean()))
        vib_delta = max(0.0, float(rec["vibration_mm_s"].mean() - base["vibration_mm_s"].mean()))
        recent_faults = float(rec["fault_count"].sum())
        recent_anom_rate = float(preds[-recent_n:].mean())

        penalty = (
            temp_delta * 2.0
            + vib_delta * 10.5
            + recent_faults * 4.5
            + recent_anom_rate * 25.0
        )
        health = float(np.clip(round(100.0 - penalty, 1), 5.0, 100.0))
        condition = _classify_condition(health)
        failure_risk = round(min(98.0, max(2.0, (100.0 - health) * 1.1)), 1)

        # Estimate days until maintenance threshold
        if health < 50:
            days_to_maint = max(1, int(round(health / 18)))
        elif health < 70:
            days_to_maint = max(4, int(round((health - 40) / 3)))
        elif health < 85:
            days_to_maint = int(round(12 + (health - 70) * 0.8))
        else:
            days_to_maint = int(round(25 + (health - 85) * 1.2))

        pred_date = (latest_ts + pd.Timedelta(days=days_to_maint)).strftime("%Y-%m-%d")

        # Identify primary degradation driver
        drivers = {
            "Excessive Vibration": vib_delta * 10.5,
            "Thermal Drift / Overheating": temp_delta * 2.0,
            "Recurring Fault Codes": recent_faults * 4.5,
        }
        top_driver, top_val = max(drivers.items(), key=lambda kv: kv[1])
        primary_issue = top_driver if top_val >= 5.0 else "Normal Operation"

        rows.append({
            "asset_id": int(aid),
            "asset_name": asset["asset_name"],
            "asset_type": asset["asset_type"],
            "status": asset["status"],
            "health_score": health,
            "condition": condition,
            "failure_risk_pct": failure_risk,
            "avg_temp_c": round(float(rec["temperature_c"].mean()), 1),
            "avg_vib_mm_s": round(float(rec["vibration_mm_s"].mean()), 2),
            "recent_faults": int(recent_faults),
            "anomalies_detected": int(preds.sum()),
            "days_to_maintenance": days_to_maint,
            "predicted_maint_date": pred_date,
            "primary_issue": primary_issue,
        })

    health_df = pd.DataFrame(rows).sort_values("health_score", ascending=True).reset_index(drop=True)
    return health_df, telem


def maintenance_kpis(health_df, maint_df):
    open_tickets = int(maint_df["status"].isin(["Open", "Scheduled", "In Progress"]).sum())
    at_risk = int(health_df["condition"].isin(["Critical", "Warning"]).sum())
    critical = int((health_df["condition"] == "Critical").sum())
    avg_health = round(float(health_df["health_score"].mean()), 1) if len(health_df) else 0.0
    # Estimated downtime reduction from proactive/scheduled vs reactive maintenance
    scheduled = int((maint_df["status"] == "Scheduled").sum())
    total_active = max(1, open_tickets)
    downtime_red = round(min(45.0, 20.0 + 25.0 * (scheduled / total_active)), 1)
    return {
        "assets_monitored": int(len(health_df)),
        "open_tickets": open_tickets,
        "predicted_failures": at_risk,
        "critical_assets": critical,
        "avg_health_score": avg_health,
        "downtime_reduction_pct": downtime_red,
    }


def health_distribution(health_df):
    order = ["Excellent", "Good", "Warning", "Critical"]
    counts = health_df["condition"].value_counts().reindex(order, fill_value=0)
    pct = (100 * counts / max(1, len(health_df))).round(1)
    return pd.DataFrame({"count": counts, "pct": pct})


def maintenance_schedule(health_df):
    actions = {
        "Excessive Vibration": "Inspect bearings, shaft alignment, and mounting bolts; lubricate or balance rotor.",
        "Thermal Drift / Overheating": "Clean heat exchangers/filters, verify coolant flow, and check thermal sensors.",
        "Recurring Fault Codes": "Run controller diagnostics, inspect wiring/relays, and test backup interlocks.",
        "Normal Operation": "Continue routine preventive inspection on schedule.",
    }
    sched = health_df[[
        "asset_id", "asset_name", "asset_type", "health_score", "condition",
        "failure_risk_pct", "days_to_maintenance", "predicted_maint_date", "primary_issue"
    ]].copy()
    sched["recommended_action"] = sched["primary_issue"].map(actions)
    return sched.sort_values("days_to_maintenance", ascending=True).reset_index(drop=True)


def maintenance_recommendations(health_df, maint_df):
    recs = []
    open_asset_ids = set(maint_df[maint_df["status"].isin(["Open", "Scheduled", "In Progress"])]["asset_id"])

    crit = health_df[health_df["condition"] == "Critical"]
    for _, r in crit.iterrows():
        recs.append({
            "priority": "High",
            "category": f"Critical Asset: {r['asset_name']}",
            "finding": f"Health score {r['health_score']}/100 ({r['failure_risk_pct']}% failure risk) — {r['primary_issue']}.",
            "action": f"Dispatch technician within {r['days_to_maintenance']} day(s) (by {r['predicted_maint_date']}).",
        })

    warn = health_df[health_df["condition"] == "Warning"]
    for _, r in warn.iterrows():
        ticket_note = "Work order already scheduled." if r["asset_id"] in open_asset_ids else "No active work order found."
        recs.append({
            "priority": "Medium",
            "category": f"Warning Asset: {r['asset_name']}",
            "finding": f"Health score {r['health_score']}/100 — {r['primary_issue']}. {ticket_note}",
            "action": f"Schedule preventive maintenance before {r['predicted_maint_date']}.",
        })

    if not recs:
        recs.append({
            "priority": "Low",
            "category": "Fleet Health",
            "finding": "All monitored assets are in Good or Excellent condition.",
            "action": "Maintain standard preventive inspection intervals.",
        })
    return recs
