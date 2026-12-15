"""Step 1 - DATA. Builds a synthetic facility energy dataset and stores it in SQLite
using the schema from the project PDF (FACILITIES, ENERGY_USAGE).
Ground-truth anomaly labels go in a separate table (ENERGY_LABELS) so we can
measure detector accuracy honestly."""
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path(__file__).parent / "data" / "facility.db"


def generate(days=90, seed=42, start="2026-08-01", anomaly_rate=0.05):
    rng = np.random.default_rng(seed)
    ts = pd.date_range(start, periods=days * 24, freq="h")
    n = len(ts)
    hour, dow = ts.hour.values, ts.dayofweek.values
    weekend = dow >= 5
    occupied = (~weekend) & (hour >= 8) & (hour < 19)
    temp = 28 + 5 * np.sin(2 * np.pi * (hour - 9) / 24)  # daily outdoor temperature curve

    # normal behaviour of each sub-meter (kWh per hour)
    hvac = np.where(occupied, 42 + 1.5 * (temp - 28), np.where(weekend, 8, 12)) + rng.normal(0, 2, n)
    lighting = np.where(occupied, 18, 3) + rng.normal(0, 1, n)
    equipment = np.where(occupied, 25, 7) + rng.normal(0, 1.5, n)
    other = 6 + rng.normal(0, 0.5, n)
    water = np.where(occupied, 450, 60) + rng.normal(0, 30, n)  # litres per hour

    # inject labelled anomalies
    label = np.zeros(n, dtype=bool)
    atype = np.array([""] * n, dtype=object)
    kinds = rng.choice(["hvac_after_hours", "lighting_left_on", "power_spike", "water_leak"],
                       size=int(round(anomaly_rate * n)), p=[0.3, 0.3, 0.2, 0.2])
    off_hours, anywhere = np.where(~occupied)[0], np.arange(n)
    for k in kinds:
        pool = off_hours if k in ("hvac_after_hours", "lighting_left_on") else anywhere
        i = int(rng.choice(pool))
        while label[i]:
            i = int(rng.choice(pool))
        label[i], atype[i] = True, k
        if k == "hvac_after_hours":
            hvac[i] += rng.uniform(30, 45)
        elif k == "lighting_left_on":
            lighting[i] += rng.uniform(12, 16)
        elif k == "power_spike":
            equipment[i] += rng.uniform(35, 60)
        else:
            water[i] += rng.uniform(300, 600)

    hvac, lighting, equipment, other, water = [np.clip(x, 0, None) for x in (hvac, lighting, equipment, other, water)]
    energy = pd.DataFrame({
        "energy_id": np.arange(1, n + 1), "facility_id": 1,
        "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
        "electricity_usage": (hvac + lighting + equipment + other).round(2),  # kWh
        "water_usage": water.round(1),                                        # litres
        "hvac_kwh": hvac.round(2), "lighting_kwh": lighting.round(2),
        "equipment_kwh": equipment.round(2), "other_kwh": other.round(2)})
    labels = pd.DataFrame({"energy_id": energy.energy_id, "is_anomaly": label.astype(int), "anomaly_type": atype})
    facilities = pd.DataFrame([{"facility_id": 1, "facility_name": "Demo Campus", "facility_type": "Corporate Office", "location": "Demo City"}])
    return facilities, energy, labels


def generate_and_save(db_path=DB_PATH, **kw):
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    facilities, energy, labels = generate(**kw)
    con = sqlite3.connect(db_path)
    facilities.to_sql("facilities", con, if_exists="replace", index=False)
    energy.to_sql("energy_usage", con, if_exists="replace", index=False)
    labels.to_sql("energy_labels", con, if_exists="replace", index=False)
    con.close()
    return db_path


def load_energy(db_path=DB_PATH):
    if not Path(db_path).exists():
        generate_and_save(db_path)
    con = sqlite3.connect(db_path)
    df = pd.read_sql("SELECT e.*, l.is_anomaly AS true_anomaly, l.anomaly_type "
                     "FROM energy_usage e JOIN energy_labels l USING(energy_id)", con, parse_dates=["timestamp"])
    con.close()
    return df


if __name__ == "__main__":
    p = generate_and_save()
    df = load_energy(p)
    print(f"Saved {len(df)} hourly rows to {p}; injected anomalies: {int(df.true_anomaly.sum())}")
