"""Step 3 - ANOMALY DETECTION.
Idea: a reading is only 'abnormal' relative to what is normal FOR THAT HOUR OF THE WEEK
(HVAC at 2 PM Tuesday is normal; at 2 AM it is not). So we
  1. compute the expected value per (weekday, hour) = median of history,
  2. take the residual (actual - expected) and scale it robustly,
  3. feed residuals to Isolation Forest.
A simple z-score on total electricity is kept as a baseline to compare against."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

FEATURES = ["electricity_usage", "water_usage", "hvac_kwh", "lighting_kwh", "equipment_kwh"]
REASONS = {"hvac_kwh": "HVAC abnormal", "lighting_kwh": "Lighting abnormal",
           "equipment_kwh": "Equipment power spike", "water_usage": "Possible water leak"}


def detect(df, contamination=0.05, seed=42):
    d = df.copy()
    d["hour"], d["dow"] = d.timestamp.dt.hour, d.timestamp.dt.dayofweek
    z = pd.DataFrame(index=d.index)
    for c in FEATURES:
        expected = d.groupby(["dow", "hour"])[c].transform("median")
        resid = d[c] - expected
        mad = (resid - resid.median()).abs().median()
        z[c] = (resid - resid.median()) / (1.4826 * mad + 1e-9)
        d[c + "_expected"] = expected
    model = IsolationForest(n_estimators=200, contamination=contamination, random_state=seed)
    d["flagged"] = model.fit_predict(z) == -1
    d["score"] = -model.score_samples(z)
    d["flagged_baseline"] = z["electricity_usage"].abs() > 3.5
    d["reason"] = np.where(d.flagged, z[list(REASONS)].abs().idxmax(axis=1).map(REASONS), "")
    d["expected"] = d["electricity_usage_expected"]
    d["excess_kwh"] = np.where(d.flagged, (d.electricity_usage - d.expected).clip(lower=0), 0.0).round(2)
    return d


def evaluate(d):
    y = d.true_anomaly.astype(bool)
    rows = []
    for name, col in [("Isolation Forest", "flagged"), ("Z-score baseline", "flagged_baseline")]:
        p = d[col]
        rows.append({"model": name, "accuracy": accuracy_score(y, p), "precision": precision_score(y, p),
                     "recall": recall_score(y, p), "f1": f1_score(y, p)})
    return pd.DataFrame(rows).set_index("model").round(3)
