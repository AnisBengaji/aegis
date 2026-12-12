"""Train the final Aegis detection models on UNSW-NB15 and export one bundle.

    python scripts/train_export.py [path/to/UNSW_NB15_training-set.csv]

Saves models/aegis_bundle.joblib = {scaler, feat_names, rf, ae, ae_threshold}.
The RandomForest is used for both detection and SHAP; the autoencoder (trained
on normal only) is the zero-day net; feat_names pins the column layout so new
flows can be aligned at inference time.
"""
import sys
import os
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


def find_data():
    for p in [ROOT / "data/UNSW_NB15_training-set.csv",
              pathlib.Path("data/UNSW_NB15_training-set.csv")]:
        if p.exists():
            return str(p)
    raise SystemExit("put UNSW_NB15_training-set.csv in data/, or pass its path")


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else find_data()
    print("training on", data)

    raw = pd.read_csv(data)
    raw.columns = [c.strip().lower() for c in raw.columns]
    y = raw["label"].astype(int).to_numpy()
    family = (raw["attack_cat"].fillna("normal").astype(str).str.strip().str.lower()
              .replace({"": "normal"}).to_numpy()
              if "attack_cat" in raw.columns else None)

    X = raw.drop(columns=[c for c in ("id", "label", "attack_cat") if c in raw.columns])
    cat = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    X = pd.get_dummies(X, columns=cat, dummy_na=False)
    X = X.replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)
    feat = list(X.columns)

    itr, _ = train_test_split(np.arange(len(X)), test_size=0.3,
                              random_state=42, stratify=y)
    # fit on arrays (no DataFrame feature names) so inference never warns
    scaler = StandardScaler().fit(X.iloc[itr].to_numpy())
    Xtr = scaler.transform(X.iloc[itr].to_numpy())
    ytr = y[itr]

    # binary detector (also used for SHAP)
    rf = RandomForestClassifier(n_estimators=200, random_state=42,
                                class_weight="balanced", n_jobs=-1).fit(Xtr, ytr)

    # multiclass family classifier: names the attack type of a flagged flow
    fam_clf = None
    if family is not None:
        fam_clf = RandomForestClassifier(n_estimators=200, random_state=42,
                                         class_weight="balanced", n_jobs=-1)
        fam_clf.fit(Xtr, family[itr])

    # autoencoder: trained on normal only -> zero-day net
    Xn = Xtr[ytr == 0]
    n = Xtr.shape[1]
    ae = MLPRegressor(hidden_layer_sizes=(n, max(2, n // 2), n),
                      max_iter=300, random_state=42).fit(Xn, Xn)
    thr = float(np.percentile(((ae.predict(Xn) - Xn) ** 2).mean(1), 99))

    (ROOT / "models").mkdir(exist_ok=True)
    out = ROOT / "models/aegis_bundle.joblib"
    joblib.dump({"scaler": scaler, "feat_names": feat,
                 "rf": rf, "fam_clf": fam_clf, "ae": ae, "ae_threshold": thr}, out)
    fams = sorted(set(family)) if family is not None else "(none)"
    print(f"saved {out} | features {len(feat)} | ae_threshold {thr:.6f} | families {fams}")


if __name__ == "__main__":
    main()
