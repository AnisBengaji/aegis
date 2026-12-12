"""Calibrate the live detector's anomaly model on THIS network's normal traffic.

Capture ~10 minutes of ordinary, attack-free traffic, then:
    sudo suricata -i eth0           # let it log normal use to eve.json
    python scripts/baseline_calibrate.py /var/log/suricata/eve.json

Re-fits the autoencoder (and its own scaler + threshold) on the local-normal
flows and writes them back into models/aegis_live_bundle.joblib. The classifier
and family model are kept as-is. After this, everyday traffic on this network
reads as "normal" and genuine anomalies (scans, floods) stand out.
"""
import sys
import json
import ipaddress
import pathlib
import numpy as np
import pandas as pd
import joblib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPRegressor
from live_features import features_from_suricata, vectorize, LIVE_FEATURES


def scorable(meta):
    try:
        for ip in (meta.get("src_ip"), meta.get("dest_ip")):
            a = ipaddress.ip_address(str(ip))
            if a.version != 4 or a.is_multicast or a.is_reserved or a.is_link_local:
                return False
        return True
    except ValueError:
        return False


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/baseline_calibrate.py <benign eve.json>")
    eve = sys.argv[1]
    bundle_path = ROOT / "models/aegis_live_bundle.joblib"
    bundle = joblib.load(bundle_path)

    rows = []
    with open(eve) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("event_type") != "flow":
                continue
            core, meta = features_from_suricata(ev)
            if scorable(meta):
                rows.append(vectorize(core))

    if len(rows) < 50:
        raise SystemExit(f"only {len(rows)} usable benign flows - capture more normal traffic "
                         "(aim for a few hundred).")

    X = pd.DataFrame(rows, columns=LIVE_FEATURES).astype(float).to_numpy()
    print(f"calibrating on {len(X)} local-normal flows")

    ae_scaler = StandardScaler().fit(X)
    Xb = np.clip(ae_scaler.transform(X), -5, 5)
    n = Xb.shape[1]
    ae = MLPRegressor(hidden_layer_sizes=(n, max(2, n // 2), n),
                      max_iter=400, random_state=42).fit(Xb, Xb)
    err = ((ae.predict(Xb) - Xb) ** 2).mean(1)
    thr = float(np.percentile(err, 99))

    bundle["ae"] = ae
    bundle["ae_scaler"] = ae_scaler
    bundle["ae_threshold"] = thr
    joblib.dump(bundle, bundle_path)
    print(f"recalibrated anomaly model -> {bundle_path}")
    print(f"local-normal error: median {np.median(err):.4f}  threshold(99pct) {thr:.4f}")


if __name__ == "__main__":
    main()
