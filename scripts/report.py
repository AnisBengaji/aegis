"""Evaluation report for the live detector + LLM analyst on labeled NetFlow data.

    python scripts/report.py data/NF-UNSW-NB15-V2.parquet --sample 20000 --triage 100
    python scripts/report.py data/NF-UNSW-NB15-V2.parquet --triage 0            # detector only (no LLM)
    python scripts/report.py data/NF-UNSW-NB15-V2.parquet --model qwen3:4b --triage 100

Reports detector precision/recall/F1/ROC-AUC against ground truth, then — for a
sample of flagged flows — how the LLM analyst changes precision (the false-
positive filter), with per-triage latency. Everything the thesis needs as
measured numbers.
"""
import sys
import time
import argparse
import pathlib
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, confusion_matrix
from detector import load_detector
from live_features import features_from_netflow, vectorize, LIVE_FEATURES
from rag import KnowledgeBase
from analyst import Analyst
from respond import Responder
from config import load as load_config


def load_any(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def auc(y, score):
    return roc_auc_score(y, score) if len(np.unique(y)) > 1 else float("nan")


def main():
    cfg = load_config()
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--sample", type=int, default=20000, help="rows to evaluate the detector on")
    ap.add_argument("--triage", type=int, default=100, help="flagged flows to send to the LLM (0 = skip)")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()

    det = load_detector(ROOT / cfg["paths"]["live_bundle"])

    raw = load_any(a.data)
    raw.columns = [c.strip().lower() for c in raw.columns]
    if len(raw) > a.sample:
        raw = raw.sample(a.sample, random_state=0).reset_index(drop=True)
    y = raw["label"].astype(int).to_numpy()

    X = pd.DataFrame([vectorize(features_from_netflow(r)) for r in raw.to_dict("records")],
                     columns=LIVE_FEATURES)
    Xs, proba, err, hit = det.detect(X)

    # ---- detector metrics ----
    pr, rc, f1, _ = precision_recall_fscore_support(y, hit.astype(int), average="binary", zero_division=0)
    tn, fp, fn, tp = confusion_matrix(y, hit.astype(int)).ravel()
    print(f"\n=== DETECTOR  (n={len(y)}, attacks={y.mean():.0%}) ===")
    print(f"  precision {pr:.3f}   recall {rc:.3f}   F1 {f1:.3f}   FPR {fp/(fp+tn):.3f}")
    print(f"  ROC-AUC  classifier {auc(y, proba):.3f}   autoencoder {auc(y, err):.3f}")

    if a.triage <= 0:
        print("\n(skipped LLM triage; --triage 0)\n")
        return

    # ---- analyst stage on a sample of flagged flows ----
    kb = KnowledgeBase(ROOT / cfg["paths"]["kb"]).load()
    analyst = Analyst(kb=kb, model=a.model or cfg["ollama"]["analyst_model"],
                      host=cfg["ollama"]["url"], log="report_incidents.jsonl")
    responder = Responder(**{k: cfg["responder"][k] for k in
                             ("block_conf", "ratelimit_conf", "escalate_after")},
                          enforce=False, log="report_actions.jsonl")

    flagged = np.where(hit)[0][:a.triage]
    kept_atk = kept_tot = mon_benign = mon_attack = 0
    lat = []
    for i in flagged:
        i = int(i)
        ev = {"classifier_score": float(proba[i]), "autoencoder_error": float(err[i]),
              "predicted_family": det.family(Xs[i:i + 1]), "top_features": det.explain(Xs[i:i + 1])}
        t0 = time.time()
        inc = analyst.triage(ev)
        lat.append(time.time() - t0)
        act = responder.decide(inc, source=f"eval-{i}")
        if act["tier"] == "monitor":
            mon_benign += (y[i] == 0)
            mon_attack += (y[i] == 1)
        else:
            kept_tot += 1
            kept_atk += (y[i] == 1)

    before = y[flagged].mean()                       # precision of raw detector alerts
    after = (kept_atk / kept_tot) if kept_tot else float("nan")   # precision after analyst filtering
    print(f"\n=== LLM ANALYST FILTER  (model={analyst.model}, triaged {len(flagged)} flagged flows) ===")
    print(f"  downgraded to monitor: {mon_benign} truly benign (filtered)  |  {mon_attack} real attacks (SUPPRESSED)")
    print(f"  alert precision  before analyst {before:.3f}  ->  after analyst {after:.3f}")
    print(f"  triage latency   median {np.median(lat):.2f}s   mean {np.mean(lat):.2f}s\n")
    print("logs: report_incidents.jsonl, report_actions.jsonl")


if __name__ == "__main__":
    main()
