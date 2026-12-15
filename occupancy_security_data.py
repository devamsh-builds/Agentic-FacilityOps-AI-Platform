"""Step 1 (Milestone 3) - Synthetic occupancy records and security events
stored in the shared SQLite database (data/facility.db) using the PDF schema."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "facility.db"

ZONE_CAPACITY = {
    "Office Floors": 300,
    "Meeting Rooms": 120,
    "Common Areas": 150,
    "Parking Areas": 200,
}


def generate_occupancy_security_data(days=30, seed=42, end="2026-10-29 23:00:00"):
    rng = np.random.default_rng(seed + 200)
    ts = pd.date_range(end=end, periods=days * 24, freq="h")
    n = len(ts)
    hour = ts.hour.values
    dow = ts.dayofweek.values
    weekend = dow >= 5

    # Smooth workday occupancy curve peaking ~11:00 and ~15:00
    work_curve = np.exp(-0.5 * ((hour - 13.0) / 3.2) ** 2)
    occ_rows = []
    oid = 1

    zone_profiles = {
        "Office Floors": (0.82, 0.08, 12),
        "Meeting Rooms": (0.68, 0.04, 8),
        "Common Areas": (0.52, 0.06, 9),
        "Parking Areas": (0.45, 0.10, 10),
    }

    for zone, (wk_peak, we_base, noise_sd) in zone_profiles.items():
        cap = ZONE_CAPACITY[zone]
        expected_frac = np.where(weekend, we_base, 0.06 + wk_peak * work_curve)
        counts = np.round(cap * expected_frac + rng.normal(0, noise_sd, n)).astype(int)
        counts = np.clip(counts, 0, int(cap * 1.25))

        # Inject a few overcrowding events during occupied hours
        if zone in ("Meeting Rooms", "Office Floors"):
            occ_idx = rng.choice(np.where((~weekend) & (hour >= 10) & (hour <= 16))[0], size=4, replace=False)
            counts[occ_idx] = rng.integers(int(cap * 1.03), int(cap * 1.18), size=4)

        for j in range(n):
            occ_rows.append({
                "occupancy_id": oid,
                "facility_id": 1,
                "zone": zone,
                "occupancy_count": int(counts[j]),
                "timestamp": ts[j].strftime("%Y-%m-%d %H:%M:%S"),
            })
            oid += 1

    # Security events across the same 30-day window
    event_catalog = [
        ("Authorized Badge Access", "Low", 0.55),
        ("Visitor Check-In", "Low", 0.22),
        ("CCTV Motion Alert", "Medium", 0.11),
        ("Tailgating Detected", "Medium", 0.06),
        ("Unauthorized Access Attempt", "High", 0.04),
        ("After-Hours Door Forced", "Critical", 0.02),
    ]
    types = [e[0] for e in event_catalog]
    sev_map = {e[0]: e[1] for e in event_catalog}
    probs = [e[2] for e in event_catalog]

    n_events = 140
    ev_times = np.sort(rng.choice(ts, size=n_events, replace=True))
    ev_choices = rng.choice(types, size=n_events, p=probs)

    sec_rows = []
    sec_alerts = []
    for eid, (ets, etype) in enumerate(zip(ev_times, ev_choices), start=1):
        sev = sev_map[etype]
        ts_str = pd.Timestamp(ets).strftime("%Y-%m-%d %H:%M:%S")
        sec_rows.append({
            "event_id": eid,
            "facility_id": 1,
            "event_type": etype,
            "severity": sev,
            "timestamp": ts_str,
        })
        if sev in ("High", "Critical"):
            sec_alerts.append({
                "facility_id": 1,
                "alert_type": f"Security Alert: {etype}",
                "severity": sev,
                "created_at": ts_str,
            })

    return pd.DataFrame(occ_rows), pd.DataFrame(sec_rows), pd.DataFrame(sec_alerts)


def ensure_occupancy_security_tables(db_path=DB_PATH, force=False):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db_path)
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
    needed = {"occupancy_records", "security_events"}
    if force or not needed.issubset(tables):
        occ, sec, sec_alerts = generate_occupancy_security_data()
        occ.to_sql("occupancy_records", con, if_exists="replace", index=False)
        sec.to_sql("security_events", con, if_exists="replace", index=False)

        # Merge security alerts into alerts table if alerts exists, else create it
        if "alerts" in tables and not force:
            existing = pd.read_sql("SELECT * FROM alerts", con)
            existing = existing[~existing["alert_type"].str.startswith("Security Alert:", na=False)]
            next_id = int(existing["alert_id"].max()) + 1 if len(existing) else 1
        else:
            existing = pd.DataFrame(columns=["alert_id", "facility_id", "alert_type", "severity", "created_at"])
            next_id = 1

        if len(sec_alerts):
            sec_alerts = sec_alerts.copy()
            sec_alerts.insert(0, "alert_id", np.arange(next_id, next_id + len(sec_alerts)))
            combined = pd.concat([existing, sec_alerts], ignore_index=True)
            combined.to_sql("alerts", con, if_exists="replace", index=False)
    con.close()


def load_occupancy(db_path=DB_PATH):
    ensure_occupancy_security_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM occupancy_records", con, parse_dates=["timestamp"])
    con.close()
    return df


def load_security_events(db_path=DB_PATH):
    ensure_occupancy_security_tables(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT * FROM security_events ORDER BY timestamp DESC", con, parse_dates=["timestamp"])
    con.close()
    return df


def add_security_alert(event_type, severity="High", facility_id=1, db_path=DB_PATH):
    ensure_occupancy_security_tables(db_path)
    con = sqlite3.connect(db_path)
    now_str = pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")
    next_ev = int(con.execute("SELECT COALESCE(MAX(event_id), 0) + 1 FROM security_events").fetchone()[0])
    con.execute(
        "INSERT INTO security_events (event_id, facility_id, event_type, severity, timestamp) "
        "VALUES (?, ?, ?, ?, ?)",
        (next_ev, int(facility_id), event_type, severity, now_str),
    )
    next_al = int(con.execute("SELECT COALESCE(MAX(alert_id), 0) + 1 FROM alerts").fetchone()[0])
    con.execute(
        "INSERT INTO alerts (alert_id, facility_id, alert_type, severity, created_at) "
        "VALUES (?, ?, ?, ?, ?)",
        (next_al, int(facility_id), f"Security Alert: {event_type}", severity, now_str),
    )
    con.commit()
    con.close()
    return next_ev, next_al


if __name__ == "__main__":
    ensure_occupancy_security_tables(force=True)
    print("Occupancy rows:", len(load_occupancy()), "| Security events:", len(load_security_events()))
