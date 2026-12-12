"""Aegis — Milestone 1: the baseline supervised detector.

Trains a classifier on labeled flow data and reports the metrics that matter
(precision/recall/F1, ROC-AUC, confusion matrix, false-positive rate). This is
your first measurable result and the baseline every later layer is compared to.

    python src/train_classifier.py --data data/sample.csv
    python src/train_classifier.py --data data/UNSW_NB15_training-set.csv --label-col label
    python src/train_classifier.py --data data/cicids.csv --model rf
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run from anywhere

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             roc_auc_score, precision_recall_fscore_support)

from features import load_dataset


def build_model(kind: str):
    if kind == "rf":
        return RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42,
                                      class_weight="balanced")
    # HistGradientBoosting: strong, fast, built into sklearn (no xgboost needed)
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1,
                                          random_state=42)


def main() -> None:
    ap = argparse.ArgumentParser(description="Aegis baseline flow classifier")
    ap.add_argument("--data", required=True, help="path to a labeled flow CSV")
    ap.add_argument("--label-col", default=None, help="label column name (auto-detected if omitted)")
    ap.add_argument("--model", default="hgb", choices=["hgb", "rf"],
                    help="hgb = HistGradientBoosting (default), rf = RandomForest")
    ap.add_argument("--out", default="models", help="output dir for the model + report")
    ap.add_argument("--test-size", type=float, default=0.3)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    print(f"[aegis] loading {args.data} …")
    Xtr, Xte, ytr, yte, feat_names, scaler = load_dataset(
        args.data, label_col=args.label_col, test_size=args.test_size)
    print(f"[aegis] train={Xtr.shape[0]}  test={Xte.shape[0]}  features={Xtr.shape[1]}  "
          f"attack rate={ytr.mean():.1%}")

    print(f"[aegis] training {args.model} …")
    clf = build_model(args.model).fit(Xtr, ytr)

    pred = clf.predict(Xte)
    proba = clf.predict_proba(Xte)[:, 1]

    # headline metrics
    p, r, f1, _ = precision_recall_fscore_support(yte, pred, average="binary", zero_division=0)
    try:
        auc = roc_auc_score(yte, proba)
    except ValueError:
        auc = float("nan")
    cm = confusion_matrix(yte, pred)
    tn, fp, fn, tp = cm.ravel() if cm.size == 4 else (0, 0, 0, 0)
    fpr = fp / (fp + tn) if (fp + tn) else 0.0   # the operational killer: false-positive rate

    report = (
        "=== Aegis baseline detector ===\n"
        f"model            : {args.model}\n"
        f"features         : {Xtr.shape[1]}\n"
        f"test samples     : {Xte.shape[0]}\n\n"
        f"precision        : {p:.4f}\n"
        f"recall           : {r:.4f}\n"
        f"f1               : {f1:.4f}\n"
        f"roc-auc          : {auc:.4f}\n"
        f"false-pos rate   : {fpr:.4f}   (fp={fp}, tn={tn})\n\n"
        f"confusion matrix [[tn fp][fn tp]]:\n{cm}\n\n"
        + classification_report(yte, pred, target_names=["normal", "attack"], zero_division=0)
    )
    print("\n" + report)

    with open(os.path.join(args.out, "baseline_report.txt"), "w") as fh:
        fh.write(report)
    joblib.dump({"model": clf, "scaler": scaler, "features": feat_names},
                os.path.join(args.out, "baseline.joblib"))
    print(f"[aegis] saved model + report to {args.out}/")


if __name__ == "__main__":
    main()
