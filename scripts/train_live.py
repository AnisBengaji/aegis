"""Train the LIVE detector on a NetFlow-V2 dataset (features computable from
Suricata), and export models/aegis_live_bundle.joblib.

    python scripts/train_live.py data/NF-UNSW-NB15-V2.parquet
    python scripts/train_live.py data/NF-UNSW-NB15-V2.parquet --feedback feedback.jsonl

The bundle has the same shape as the offline one, so detector.py loads it
unchanged; only the feature set differs (the live, Suricata-computable one).
With --feedback, operator corrections are folded back in (the Learn loop).
"""
import sys
import json
import argparse
import pathlib
import numpy as np
import pandas as pd
import joblib

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPRegressor
from live_features import features_from_netflow, vectorize, LIVE_FEATURES


def load_any(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--sample", type=int, default=300_000)
    ap.add_argument("--feedback", help="feedback.jsonl of operator corrections to fold in")
    ap.add_argument("--feedback-weight", type=int, default=50,
                    help="times to replicate each correction so a few examples actually matter")
    a = ap.parse_args()
    path, sample = a.data, a.sample

    raw = load_any(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    if len(raw) > sample:
        raw = raw.sample(sample, random_state=42).reset_index(drop=True)
    print(f"loaded {len(raw)} rows from {path}")

    y = raw["label"].astype(int).to_numpy()
    fam = (raw.get("attack", pd.Series(["normal"] * len(raw))).astype(str)
           .str.strip().str.lower().replace({"benign": "normal", "": "normal"}).to_numpy())

    # core fields -> shared vectorizer (same function the sensor uses)
    X = pd.DataFrame([vectorize(features_from_netflow(r)) for r in raw.to_dict("records")],
                     columns=LIVE_FEATURES).astype(float)

    # ---- fold in operator corrections (the feedback / Learn loop) ----
    if a.feedback and (ROOT / a.feedback).exists():
        fb = [json.loads(l) for l in (ROOT / a.feedback).read_text().splitlines() if l.strip()]
        if fb:
            rows = pd.DataFrame([f["vector"] for f in fb]).reindex(columns=LIVE_FEATURES,
                                                                   fill_value=0).astype(float)
            rows = pd.concat([rows] * max(1, a.feedback_weight), ignore_index=True)
            fb_y = np.array([f["label"] for f in fb] * max(1, a.feedback_weight))
            fb_fam = np.array([f["family"] for f in fb] * max(1, a.feedback_weight))
            X = pd.concat([X, rows], ignore_index=True)
            y = np.concatenate([y, fb_y])
            fam = np.concatenate([fam, fb_fam])
            print(f"folded in {len(fb)} corrections x{a.feedback_weight} = {len(fb)*a.feedback_weight} rows")

    itr, _ = train_test_split(np.arange(len(X)), test_size=0.3, random_state=42, stratify=y)
    scaler = StandardScaler().fit(X.iloc[itr].to_numpy())
    Xtr = scaler.transform(X.iloc[itr].to_numpy())
    ytr = y[itr]

    rf = RandomForestClassifier(n_estimators=200, random_state=42,
                                class_weight="balanced", n_jobs=-1).fit(Xtr, ytr)
    fam_clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                     class_weight="balanced", n_jobs=-1).fit(Xtr, fam[itr])

    Xn = Xtr[ytr == 0]
    n = Xtr.shape[1]
    ae = MLPRegressor(hidden_layer_sizes=(n, max(2, n // 2), n),
                      max_iter=300, random_state=42).fit(Xn, Xn)
    thr = float(np.percentile(((ae.predict(Xn) - Xn) ** 2).mean(1), 99))

    (ROOT / "models").mkdir(exist_ok=True)
    out = ROOT / "models/aegis_live_bundle.joblib"
    joblib.dump({"scaler": scaler, "feat_names": LIVE_FEATURES,
                 "rf": rf, "fam_clf": fam_clf, "ae": ae, "ae_threshold": thr}, out)
    print(f"saved {out} | {len(LIVE_FEATURES)} live features | families {sorted(set(fam))}")


if __name__ == "__main__":
    main()
