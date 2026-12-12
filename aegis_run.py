"""Aegis end-to-end pipeline: detect -> explain -> triage (LLM) -> respond.

    export OLLAMA_URL=http://192.168.233.1:11434
    python aegis_run.py --data data/UNSW_NB15_training-set.csv --limit 15
    python aegis_run.py --enforce        # actually apply nftables rules (on the sensor)

Reads flows from a CSV, runs the exported detector, triages each flagged flow
with the LLM analyst, and lets the responder decide a graduated action. Writes
incidents.jsonl and actions.jsonl.
"""
import argparse
import pathlib
import sys
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")   # keep the terminal readable

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from detector import load_detector
from rag import KnowledgeBase
from analyst import Analyst
from respond import Responder
from config import load as load_config

CFG = load_config()
_SRC_COLS = ("srcip", "src_ip", "saddr", "ipv4_src_addr")


def pick_source(raw, i):
    lower = {c.lower(): c for c in raw.columns}
    for key in _SRC_COLS:
        if key in lower:
            return str(raw.iloc[i][lower[key]])
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data/UNSW_NB15_training-set.csv"))
    ap.add_argument("--limit", type=int, default=15)
    ap.add_argument("--enforce", action="store_true",
                    help="actually run the nftables rules (default: dry-run)")
    ap.add_argument("--model", default=None,
                    help="Ollama model for the analyst (default: $ANALYST_MODEL or qwen3:8b)")
    a = ap.parse_args()

    det = load_detector(ROOT / CFG["paths"]["bundle"])
    kb = KnowledgeBase(ROOT / CFG["paths"]["kb"]).load()
    analyst = Analyst(kb=kb, model=a.model or CFG["ollama"]["analyst_model"],
                      host=CFG["ollama"]["url"])
    r = CFG["responder"]
    responder = Responder(block_conf=r["block_conf"], ratelimit_conf=r["ratelimit_conf"],
                          escalate_after=r["escalate_after"],
                          enforce=a.enforce or r["enforce"], allowlist=r["allowlist"])

    raw = pd.read_csv(a.data)
    label_col = next((c for c in raw.columns if c.lower() == "label"), None)
    ytrue = raw[label_col].astype(int).to_numpy() if label_col else None

    Xs, proba, err, hit = det.detect(raw)
    idxs = [int(i) for i in np.where(hit)[0][:a.limit]]
    print(f"{hit.sum()} flagged of {len(raw)} flows; triaging first {len(idxs)}"
          f"{'  [ENFORCING]' if a.enforce else '  [dry-run]'}  model={analyst.model}\n")

    filtered_ok = suppressed = 0   # analyst-benign flows that were truly benign / truly attacks
    for i in idxs:
        ev = {"classifier_score": float(proba[i]),
              "autoencoder_error": float(err[i]),
              "predicted_family": det.family(Xs[i:i + 1]),
              "top_features": det.explain(Xs[i:i + 1])}
        src = pick_source(raw, i) or f"10.0.0.{i % 8}"
        inc = analyst.triage(ev)
        act = responder.decide(inc, source=src)

        truth = ""
        if ytrue is not None:
            truth = "ATTACK " if ytrue[i] == 1 else "normal "
            if act["tier"] == "monitor":                # analyst chose to do nothing
                if ytrue[i] == 1:
                    suppressed += 1
                else:
                    filtered_ok += 1
        fam = (ev["predicted_family"] or "-")[:6]
        print(f"#{i:<6} {src:<15} {truth}{fam:<7} {inc.severity.value:<8} {inc.mitre_id}  "
              f"conf={inc.confidence:.2f}  -> {act['tier']:<10} {act['command'] or ''}")

    if ytrue is not None:
        tot = filtered_ok + suppressed
        print(f"\nanalyst downgraded {tot} of {len(idxs)} flagged flows to monitor:  "
              f"{filtered_ok} truly benign (false positives filtered)  |  "
              f"{suppressed} real attacks (SUPPRESSED)")
    print("logs: incidents.jsonl (analyst)  |  actions.jsonl (responder)")


if __name__ == "__main__":
    main()

