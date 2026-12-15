"""Step 2 & 3 (Milestone 4) - Cost Optimization & Facility Intelligence Engine:
Operational expenditure analysis, budget compliance, vendor utilization,
ROI projections, cross-agent Facility Health Score, and executive reports."""
import pandas as pd
import analytics as A
import maintenance as M
import occupancy_security as OS
from cost_data import MONTHLY_BUDGET_INR, VENDOR_ALLOCATIONS


def cost_distribution(cost_df):
    grp = cost_df.groupby("category")["amount"].sum().sort_values(ascending=False)
    total = max(1.0, float(grp.sum()))
    df = grp.reset_index()
    df.columns = ["category", "amount_inr"]
    df["share_pct"] = (100 * df["amount_inr"] / total).round(1)
    df["amount_inr"] = df["amount_inr"].round(2)
    return df


def budget_compliance(cost_df):
    recent = cost_df[cost_df["report_date"] > cost_df["report_date"].max() - pd.Timedelta(days=30)]
    actuals = recent.groupby("category")["amount"].sum().to_dict()
    rows = []
    for cat, budget in MONTHLY_BUDGET_INR.items():
        act = round(float(actuals.get(cat, 0.0)), 2)
        var = round(budget - act, 2)
        util = round(100.0 * act / budget, 1) if budget else 0.0
        status = "Over Budget" if util > 100 else ("Near Limit" if util >= 90 else "Within Budget")
        rows.append({
            "category": cat,
            "actual_30d_inr": act,
            "budget_30d_inr": budget,
            "variance_inr": var,
            "utilization_pct": util,
            "status": status,
        })
    return pd.DataFrame(rows)


def vendor_utilization_df():
    df = pd.DataFrame(VENDOR_ALLOCATIONS)
    df["status"] = df["utilization_pct"].apply(
        lambda u: "Underutilized" if u < 70 else ("Optimal" if u <= 92 else "High Load")
    )
    return df


def daily_cost_trend(cost_df):
    return (
        cost_df.groupby(["report_date", "category"])["amount"]
        .sum()
        .reset_index()
        .sort_values("report_date")
    )


def savings_opportunities(energy_df, health_df, occ_df, cost_df, tariff=A.TARIFF):
    opps = []

    # 1. Energy waste reduction (scaled to annual)
    ek = A.kpis(energy_df, tariff=tariff)
    wasted_90d = float(ek["wasted_cost"])
    # Ensure meaningful INR projection even when demo tariff is small
    energy_annual_inr = round(max(wasted_90d * 4.0, float(ek["wasted_kwh"]) * max(tariff, 6.0) * 4.0), 0)
    opps.append({
        "priority": "High",
        "domain": "Energy",
        "opportunity": "Eliminate After-Hours HVAC & Lighting Waste",
        "annual_savings_inr": energy_annual_inr,
        "action": f"Automate BMS schedules to recover ~{ek['wasted_kwh']:,.0f} kWh/quarter of anomalous consumption.",
    })

    # 2. Predictive maintenance vs reactive repair
    crit_warn = int(health_df["condition"].isin(["Critical", "Warning"]).sum())
    maint_annual_inr = round(crit_warn * 28500.0, 0)
    opps.append({
        "priority": "High",
        "domain": "Maintenance",
        "opportunity": "Prevent Unplanned Downtime on At-Risk Assets",
        "annual_savings_inr": maint_annual_inr,
        "action": f"Complete scheduled interventions on {crit_warn} Critical/Warning assets before failure.",
    })

    # 3. Space consolidation from low-utilization zones
    zu = OS.zone_utilization(occ_df)
    low_zones = zu[zu["utilization_pct"] < 45]
    space_annual_inr = round(max(1, len(low_zones)) * 42000.0, 0)
    z_list = ", ".join(low_zones["zone"].tolist()) if len(low_zones) else "Off-peak zones"
    opps.append({
        "priority": "Medium",
        "domain": "Occupancy",
        "opportunity": f"Consolidate Underutilized Zones ({z_list})",
        "annual_savings_inr": space_annual_inr,
        "action": "Dynamic zone-level HVAC/lighting setback when zone utilization drops below 40%.",
    })

    # 4. Vendor contract optimization
    under_vendors = [v for v in VENDOR_ALLOCATIONS if v["utilization_pct"] < 70]
    vendor_annual_inr = round(sum(v["contract_inr"] * 0.18 * 12 for v in under_vendors), 0)
    if vendor_annual_inr > 0:
        v_names = ", ".join(v["vendor"] for v in under_vendors)
        opps.append({
            "priority": "Medium",
            "domain": "Vendor & Budget",
            "opportunity": f"Renegotiate Underutilized Vendor Contracts ({v_names})",
            "annual_savings_inr": vendor_annual_inr,
            "action": "Shift fixed retainer to usage-based SLA to eliminate idle contract spend.",
        })

    return pd.DataFrame(opps).sort_values("annual_savings_inr", ascending=False).reset_index(drop=True)


def facility_health_score(energy_df, health_df, occ_df, sec_df, cost_df, tariff=A.TARIFF):
    ek = A.kpis(energy_df, tariff=tariff)
    energy_score = float(ek["efficiency_score"])
    equip_score = float(health_df["health_score"].mean()) if len(health_df) else 80.0

    ok = OS.occupancy_kpis(occ_df, sec_df)
    space_score = max(50.0, min(100.0, 92.0 - ok["overcrowding_events"] * 1.2))
    sec_score = max(50.0, min(100.0, 96.0 - ok["unauthorized_access"] * 1.1))

    bc = budget_compliance(cost_df)
    over_cnt = int((bc["status"] == "Over Budget").sum())
    budget_score = max(60.0, 96.0 - over_cnt * 8.0)

    composite = round(
        0.25 * energy_score
        + 0.25 * equip_score
        + 0.15 * space_score
        + 0.15 * sec_score
        + 0.20 * budget_score,
        1,
    )
    breakdown = {
        "Energy Efficiency": round(energy_score, 1),
        "Equipment Health": round(equip_score, 1),
        "Space Utilization": round(space_score, 1),
        "Security Posture": round(sec_score, 1),
        "Budget Compliance": round(budget_score, 1),
    }
    return composite, breakdown


def executive_kpis(cost_df, energy_df, health_df, occ_df, sec_df, tariff=A.TARIFF):
    total_90d = round(float(cost_df["amount"].sum()), 2)
    annual_run_rate = total_90d * 4.0
    opps = savings_opportunities(energy_df, health_df, occ_df, cost_df, tariff=tariff)
    roi_annual = round(float(opps["annual_savings_inr"].sum()), 0)
    cost_red_pct = round(min(45.0, 100.0 * roi_annual / max(1.0, annual_run_rate)), 1)
    health_score, health_parts = facility_health_score(energy_df, health_df, occ_df, sec_df, cost_df, tariff=tariff)
    bc = budget_compliance(cost_df)
    within = int((bc["status"] != "Over Budget").sum())
    return {
        "total_90d_spend_inr": total_90d,
        "annual_run_rate_inr": round(annual_run_rate, 0),
        "roi_generated_inr": roi_annual,
        "cost_reduction_pct": cost_red_pct,
        "facility_health_score": health_score,
        "health_breakdown": health_parts,
        "optimizations_count": int(len(opps)),
        "budget_categories_ok": f"{within}/{len(bc)}",
    }


def generate_intelligence_report(cost_df, energy_df, health_df, maint_df, occ_df, sec_df, tariff=A.TARIFF):
    ekpis = executive_kpis(cost_df, energy_df, health_df, occ_df, sec_df, tariff=tariff)
    opps = savings_opportunities(energy_df, health_df, occ_df, cost_df, tariff=tariff)
    bc = budget_compliance(cost_df)
    lines = [
        "# Agentic FacilityOps AI — Executive Intelligence Report",
        "",
        "## 1. Executive Summary",
        f"- **Overall Facility Health Score:** {ekpis['facility_health_score']}/100",
        f"- **90-Day Operational Spend:** ₹{ekpis['total_90d_spend_inr']:,.0f}",
        f"- **Projected Annual ROI / Savings:** ₹{ekpis['roi_generated_inr']:,.0f} ({ekpis['cost_reduction_pct']}% reduction)",
        f"- **Budget Compliance:** {ekpis['budget_categories_ok']} categories within budget",
        "",
        "## 2. Facility Health Breakdown",
    ]
    for k, v in ekpis["health_breakdown"].items():
        lines.append(f"- {k}: **{v}/100**")
    lines += ["", "## 3. Budget Compliance (Last 30 Days)"]
    for _, r in bc.iterrows():
        lines.append(f"- {r['category']}: ₹{r['actual_30d_inr']:,.0f} / ₹{r['budget_30d_inr']:,.0f} ({r['utilization_pct']}% — {r['status']})")
    lines += ["", "## 4. Top Cost Optimization Opportunities"]
    for _, r in opps.iterrows():
        lines.append(f"- **[{r['priority']}] {r['opportunity']}** — Est. ₹{r['annual_savings_inr']:,.0f}/yr: {r['action']}")
    return "\n".join(lines)
