"""Step 1 (Milestone 4) - Synthetic operational cost reports stored in SQLite
using the PDF schema (COST_REPORTS: report_id, facility_id, category, amount, report_date)."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "facility.db"

MONTHLY_BUDGET_INR = {
    "Energy Costs": 165000.0,
    "Maintenance": 110000.0,
    "Security Operations": 78000.0,
    "Administrative": 82000.0,
}

VENDOR_ALLOCATIONS = [
    {"vendor": "GridPower Utility", "category": "Energy Costs", "contract_inr": 150000, "utilization_pct": 94.0},
    {"vendor": "CoolTech HVAC Services", "category": "Maintenance", "contract_inr": 65000, "utilization_pct": 88.0},
    {"vendor": "LiftCare Verticals", "category": "Maintenance", "contract_inr": 45000, "utilization_pct": 62.0},
    {"vendor": "SentinelGuard Security", "category": "Security Operations", "contract_inr": 78000, "utilization_pct": 91.0},
    {"vendor": "CampusOps Admin", "category": "Administrative", "contract_inr": 82000, "utilization_pct": 76.0},
]


def generate_cost_reports(days=90, seed=42, end="2026-10-29"):
    """Generate daily operational expenditure records across 4 categories for 90 days."""
    rng = np.random.default_rng(seed + 400)
    dates = pd.date_range(end=end, periods=days, freq="D")

    daily_base = {
        "Energy Costs": (5400.0, 420.0),
        "Maintenance": (3550.0, 650.0),
        "Security Operations": (2550.0, 180.0),
        "Administrative": (2680.0, 210.0),
    }

    rows = []
    rid = 1
    for d in dates:
        is_wknd = d.dayofweek >= 5
        for cat, (mean_amt, sd_amt) in daily_base.items():
            mult = 0.65 if (is_wknd and cat == "Energy Costs") else (0.85 if is_wknd else 1.05)
            amt = max(500.0, float(mean_amt * mult + rng.normal(0, sd_amt)))
            # Occasional reactive maintenance / energy overrun spike
            if cat == "Maintenance" and rng.random() < 0.06:
                amt += float(rng.uniform(2200, 4500))
            rows.append({
                "report_id": rid,
                "facility_id": 1,
                "category": cat,
                "amount": round(amt, 2),
                "report_date": d.strftime("%Y-%m-%d"),
            })
            rid += 1

    return pd.DataFrame(rows)


def ensure_cost_tables(db_path=DB_PATH, force=False):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    if force or "cost_reports" not in tables:
        df = generate_cost_reports()
        df.to_sql("cost_reports", con, if_exists="replace", index=False)
    con.close()


def load_cost_reports(db_path=DB_PATH):
    ensure_cost_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM cost_reports", con, parse_dates=["report_date"])
    con.close()
    return df


if __name__ == "__main__":
    ensure_cost_tables(force=True)
    df = load_cost_reports()
    print("Cost report rows:", len(df), "| Total INR:", round(df["amount"].sum(), 2))
