"""Aegis — Milestone 2: the anomaly detector (zero-day).

Train a small autoencoder to copy NORMAL traffic to itself through a narrow
bottleneck. It learns what "normal" looks like. An unseen attack reconstructs
badly -> high error -> we flag it. It only ever trains on normal, so every
attack is "unseen" -> this catches unknown/zero-day attacks a signature IDS can't.

    python src/train_autoencoder.py --data data/sample.csv

No PyTorch needed: scikit-learn's MLPRegressor is the autoencoder.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support

from features import load_dataset


def recon_error(ae, X):
    """Mean squared reconstruction error per row = how 'surprising' the row is."""
    recon = ae.predict(X)
    return np.mean((recon - X) ** 2, axis=1)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aegis autoencoder anomaly detector")
    ap.add_argument("--data", required=True)
    ap.add_argument("--label-col", default=None)
    ap.add_argument("--percentile", type=float, default=99.0,
                    help="threshold = this percentile of NORMAL errors (99 -> ~1%% FPR target)")
    ap.add_argument("--out", default="models")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    Xtr, Xte, ytr, yte, feat_names, scaler = load_dataset(args.data, label_col=args.label_col)

    # --- train on NORMAL ONLY (the model never sees an attack) ---
    Xnorm = Xtr[ytr == 0]
    n = Xtr.shape[1]
    bottleneck = max(2, n // 2)
    print(f"[aegis] training autoencoder on {len(Xnorm)} normal flows "
          f"({n} -> {bottleneck} -> {n}) …")
    ae = MLPRegressor(hidden_layer_sizes=(n, bottleneck, n),
                      activation="relu", solver="adam",
                      max_iter=300, random_state=42)
    ae.fit(Xnorm, Xnorm)                       # target == input: learn to reconstruct normal

    # --- choose the threshold from NORMAL errors only ---
    err_norm_train = recon_error(ae, Xnorm)
    threshold = np.percentile(err_norm_train, args.percentile)

    # --- evaluate on the held-out test set (normal + attacks) ---
    err_te = recon_error(ae, Xte)
    pred = (err_te > threshold).astype(int)    # 1 = anomaly/attack

    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    auc = roc_auc_score(yte, err_te)           # error itself as the score, threshold-free
    norm = yte == 0
    fpr = pred[norm].mean() if norm.any() else 0.0

    report = (
        "=== Aegis anomaly detector (autoencoder, trained on normal only) ===\n"
        f"threshold        : {threshold:.5f}  ({args.percentile:.0f}th pct of normal error)\n"
        f"detection rate   : {r:.4f}   (recall: attacks it flagged, all unseen in training)\n"
        f"precision        : {p:.4f}\n"
        f"f1               : {f1:.4f}\n"
        f"false-pos rate   : {fpr:.4f}\n"
        f"roc-auc (error)  : {auc:.4f}   (how well the error alone separates attack vs normal)\n"
    )
    print("\n" + report)
    with open(os.path.join(args.out, "autoencoder_report.txt"), "w") as fh:
        fh.write(report)
    import joblib
    joblib.dump({"autoencoder": ae, "threshold": threshold, "scaler": scaler,
                 "features": feat_names}, os.path.join(args.out, "autoencoder.joblib"))
    print(f"[aegis] saved model + report to {args.out}/")


if __name__ == "__main__":
    main()
