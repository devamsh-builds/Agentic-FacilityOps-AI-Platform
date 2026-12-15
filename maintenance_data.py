"""Step 1 (Milestone 2) - Synthetic asset inventory, sensor telemetry, maintenance logs, and alerts
stored in the shared SQLite database (data/facility.db)."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "facility.db"


def generate_maintenance_data(days=30, seed=42, end="2026-10-29"):
    rng = np.random.default_rng(seed + 100)
    asset_specs = [
        ("Chiller-01", "HVAC", 42.0, 2.1, 18.0, 48.0, "degrading"),
        ("Chiller-02", "HVAC", 38.0, 1.8, 16.0, 44.0, "healthy"),
        ("AHU-North-01", "HVAC", 31.0, 1.5, 14.0, 12.0, "warning"),
        ("AHU-South-02", "HVAC", 29.0, 1.4, 14.0, 11.5, "healthy"),
        ("Cooling-Tower-01", "HVAC", 35.0, 2.4, 17.0, 16.0, "healthy"),
        ("Main-Transformer-A", "Electrical", 52.0, 0.8, 24.0, 85.0, "healthy"),
        ("UPS-Bank-01", "Electrical", 34.0, 0.4, 24.0, 15.0, "warning"),
        ("Backup-Gen-01", "Electrical", 45.0, 3.2, 2.0, 30.0, "healthy"),
        ("Solar-Inverter-01", "Electrical", 41.0, 0.5, 10.0, 22.0, "healthy"),
        ("Elevator-Lobby-01", "Vertical Transport", 36.0, 1.9, 13.0, 18.0, "critical"),
        ("Elevator-Lobby-02", "Vertical Transport", 33.0, 1.6, 13.0, 17.5, "healthy"),
        ("Freight-Lift-01", "Vertical Transport", 35.0, 2.0, 9.0, 21.0, "healthy"),
        ("Booster-Pump-01", "Plumbing", 39.0, 2.6, 15.0, 9.5, "warning"),
        ("Booster-Pump-02", "Plumbing", 34.0, 2.0, 14.0, 9.0, "healthy"),
        ("Sump-Pump-01", "Plumbing", 32.0, 2.2, 6.0, 5.5, "healthy"),
        ("Lighting-Panel-F1", "Lighting", 28.0, 0.2, 12.0, 8.0, "healthy"),
        ("Lighting-Panel-F2", "Lighting", 29.0, 0.2, 12.0, 8.2, "healthy"),
        ("BMS-Controller-01", "Controls", 30.0, 0.1, 24.0, 1.5, "healthy"),
    ]
    ts = pd.date_range(end=end, periods=days * 4, freq="6h")
    n_pts = len(ts)
    t_norm = np.linspace(0, 1, n_pts)

    assets_rows, telem_rows, maint_rows, alert_rows = [], [], [], []
    tid, mid, aid_alert = 1, 1, 1

    for idx, (name, atype, base_temp, base_vib, base_run, base_kw, profile) in enumerate(asset_specs, start=1):
        status = "Operational" if profile == "healthy" else ("Needs Inspection" if profile == "warning" else "Critical")
        assets_rows.append({
            "asset_id": idx, "facility_id": 1, "asset_name": name,
            "asset_type": atype, "status": status,
        })

        temp_drift = 0.0 if profile == "healthy" else (8.0 * t_norm if profile == "warning" else 18.0 * (t_norm ** 1.5))
        vib_drift = 0.0 if profile == "healthy" else (1.5 * t_norm if profile == "warning" else 3.8 * (t_norm ** 1.4))
        temp = base_temp + temp_drift + rng.normal(0, 1.5, n_pts)
        vib = base_vib + vib_drift + rng.normal(0, 0.2, n_pts)
        runtime = np.clip(base_run + rng.normal(0, 1.2, n_pts), 0.5, 24.0)
        power = np.clip(base_kw * (1 + 0.08 * (vib_drift > 1.0)) + rng.normal(0, 0.6, n_pts), 0.2, None)
        faults = rng.poisson(0.02 if profile == "healthy" else (0.12 if profile == "warning" else 0.35), n_pts)

        if profile in ("warning", "critical", "degrading"):
            spike_idx = rng.choice(np.arange(n_pts // 2, n_pts), size=3, replace=False)
            temp[spike_idx] += rng.uniform(8, 15, size=3)
            vib[spike_idx] += rng.uniform(1.5, 3.0, size=3)
            faults[spike_idx] += rng.integers(1, 3, size=3)

        for j in range(n_pts):
            telem_rows.append({
                "telemetry_id": tid, "asset_id": idx,
                "timestamp": ts[j].strftime("%Y-%m-%d %H:%M:%S"),
                "temperature_c": round(float(temp[j]), 2),
                "vibration_mm_s": round(float(max(0.05, vib[j])), 2),
                "runtime_hours": round(float(runtime[j]), 2),
                "power_kw": round(float(power[j]), 2),
                "fault_count": int(faults[j]),
            })
            tid += 1

        hist_date = (ts[0] + pd.Timedelta(days=int(rng.integers(3, 18)))).strftime("%Y-%m-%d")
        maint_rows.append({
            "maintenance_id": mid, "asset_id": idx,
            "issue_type": "Routine Preventive Service",
            "maintenance_date": hist_date, "status": "Completed",
        })
        mid += 1
        if profile != "healthy":
            issue = "Excessive Vibration & Bearing Wear" if profile in ("critical", "degrading") else "Thermal Drift / Filter Fouling"
            m_status = "Open" if profile == "critical" else "Scheduled"
            m_date = (ts[-1] + pd.Timedelta(days=1 if profile == "critical" else 5)).strftime("%Y-%m-%d")
            maint_rows.append({
                "maintenance_id": mid, "asset_id": idx,
                "issue_type": issue, "maintenance_date": m_date, "status": m_status,
            })
            mid += 1
            alert_rows.append({
                "alert_id": aid_alert, "facility_id": 1,
                "alert_type": f"Predictive Maintenance: {name} ({issue})",
                "severity": "High" if profile == "critical" else "Medium",
                "created_at": ts[-1].strftime("%Y-%m-%d %H:%M:%S"),
            })
            aid_alert += 1

    return (pd.DataFrame(assets_rows), pd.DataFrame(telem_rows),
            pd.DataFrame(maint_rows), pd.DataFrame(alert_rows))


def ensure_maintenance_tables(db_path=DB_PATH, force=False):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    needed = {"assets", "asset_telemetry", "maintenance_records", "alerts"}
    if force or not needed.issubset(tables):
        assets, telem, maint, alerts = generate_maintenance_data()
        assets.to_sql("assets", con, if_exists="replace", index=False)
        telem.to_sql("asset_telemetry", con, if_exists="replace", index=False)
        maint.to_sql("maintenance_records", con, if_exists="replace", index=False)
        alerts.to_sql("alerts", con, if_exists="replace", index=False)
    con.close()


def load_assets(db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM assets", con)
    con.close()
    return df


def load_asset_telemetry(db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM asset_telemetry", con, parse_dates=["timestamp"])
    con.close()
    return df


def load_maintenance_records(db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql(
        "SELECT m.*, a.asset_name, a.asset_type FROM maintenance_records m "
        "JOIN assets a USING(asset_id) ORDER BY m.maintenance_date DESC", con
    )
    con.close()
    return df


def load_alerts(db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM alerts ORDER BY created_at DESC", con)
    con.close()
    return df


def add_maintenance_record(asset_id, issue_type, maintenance_date, status="Scheduled", db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    next_id = int(con.execute("SELECT COALESCE(MAX(maintenance_id), 0) + 1 FROM maintenance_records").fetchone()[0])
    con.execute(
        "INSERT INTO maintenance_records (maintenance_id, asset_id, issue_type, maintenance_date, status) "
        "VALUES (?, ?, ?, ?, ?)",
        (next_id, int(asset_id), issue_type, maintenance_date, status),
    )
    con.commit()
    con.close()
    return next_id


def add_alert(alert_type, severity="Medium", facility_id=1, db_path=DB_PATH):
    ensure_maintenance_tables(db_path)
    con = sqlite3.connect(db_path)
    next_id = int(con.execute("SELECT COALESCE(MAX(alert_id), 0) + 1 FROM alerts").fetchone()[0])
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    con.execute(
        "INSERT INTO alerts (alert_id, facility_id, alert_type, severity, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (next_id, int(facility_id), alert_type, severity, now_str),
    )
    con.commit()
    con.close()
    return next_id


if __name__ == "__main__":
    ensure_maintenance_tables(force=True)
    print("Assets:", len(load_assets()), "| Telemetry:", len(load_asset_telemetry()),
          "| Maintenance:", len(load_maintenance_records()), "| Alerts:", len(load_alerts()))
