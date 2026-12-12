"""Load the exported Aegis bundle and run combined detection + SHAP explanation.

Combined rule: a flow is an attack if the classifier says so OR its autoencoder
reconstruction error is above the normal-only threshold. `explain` returns the
same top-feature evidence dict the LLM analyst consumes.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import joblib
import shap


def _prepare(raw, feat_names):
    """Align an arbitrary flow frame to the trained column layout."""
    df = raw.copy()
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.drop(columns=[c for c in ("id", "label", "attack_cat") if c in df.columns])
    cat = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    df = pd.get_dummies(df, columns=cat, dummy_na=False)
    df = df.reindex(columns=feat_names, fill_value=0)
    return df.replace([np.inf, -np.inf], np.nan).fillna(0).astype(float)


class Detector:
    def __init__(self, bundle):
        self.scaler = bundle["scaler"]
        self.feat_names = bundle["feat_names"]
        self.rf = bundle["rf"]
        self.fam_clf = bundle.get("fam_clf")
        self.ae = bundle["ae"]
        self.ae_threshold = bundle["ae_threshold"]
        # optional: a separate scaler for the anomaly model, fit on LOCAL normal
        # traffic by baseline_calibrate.py. When present the autoencoder judges
        # "normal" relative to this network, not the training dataset.
        self.ae_scaler = bundle.get("ae_scaler")
        self.expl = shap.TreeExplainer(self.rf)

    def _ae_error(self, Xp):
        if self.ae_scaler is not None:
            ae_in = np.clip(self.ae_scaler.transform(Xp), -5, 5)
        else:
            ae_in = self.scaler.transform(Xp)
        return ((self.ae.predict(ae_in) - ae_in) ** 2).mean(1)

    def detect(self, raw):
        """Return (Xs, proba, error, hit) for every row in the frame."""
        Xp = _prepare(raw, self.feat_names).to_numpy()
        Xs = self.scaler.transform(Xp)              # for classifier + SHAP + family
        proba = self.rf.predict_proba(Xs)[:, 1]
        err = self._ae_error(Xp)                    # anomaly model (local-calibrated if available)
        hit = (proba >= 0.5) | (err > self.ae_threshold)
        return Xs, proba, err, hit

    def family(self, Xs_row):
        """Predicted UNSW attack family for one already-scaled row, or None."""
        if self.fam_clf is None:
            return None
        return str(self.fam_clf.predict(Xs_row)[0])

    def explain(self, Xs_row, k=4):
        """Top-k SHAP features for one already-scaled row -> evidence list."""
        sv = self.expl.shap_values(Xs_row)
        sv = sv[1] if isinstance(sv, list) else (
            np.asarray(sv)[:, :, 1] if np.asarray(sv).ndim == 3 else np.asarray(sv))
        contrib = sv[0]
        val = self.scaler.inverse_transform(Xs_row)[0]
        top = np.argsort(-np.abs(contrib))[:k]
        return [{"feature": self.feat_names[j], "value": round(float(val[j]), 2),
                 "direction": "high" if contrib[j] > 0 else "low"} for j in top]


def load_detector(path):
    return Detector(joblib.load(path))
