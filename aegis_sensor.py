"""Aegis live sensor: tail Suricata's eve.json and run the full pipeline on
real flows -> detect -> explain -> triage (LLM) -> graduated response.

    export OLLAMA_URL=http://192.168.233.1:11434
    sudo suricata -i eth0            # produces /var/log/suricata/eve.json
    python aegis_sensor.py                         # follow live
    python aegis_sensor.py --replay data/eve.json  # process an existing file, then exit
    python aegis_sensor.py --enforce               # actually apply nftables rules

Only flagged flows are triaged, and each (src, dst_port, proto) is triaged at
most once per --window seconds (dedup) so one scan is one incident, not a flood.
"""
import argparse
import ipaddress
import json
import pathlib
import sys
import time
import warnings
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")

from detector import load_detector
from live_features import features_from_suricata, vectorize, LIVE_FEATURES
from rag import KnowledgeBase
from analyst import Analyst
from respond import Responder
from config import load as load_config

CFG = load_config()


def scorable(meta):
    """Threat model is IPv4 unicast; skip multicast/broadcast/IPv6 housekeeping."""
    try:
        for ip in (meta.get("src_ip"), meta.get("dest_ip")):
            a = ipaddress.ip_address(str(ip))
            if a.version != 4 or a.is_multicast or a.is_reserved or a.is_link_local:
                return False
        return True
    except ValueError:
        return False


def follow(path, replay):
    """Yield lines. In replay mode read what's there and stop; else tail -f."""
    f = open(path, "r")
    if replay:
        for line in f:
            yield line
        f.close()
        return
    f.seek(0, 2)  # live: start at end of file
    while True:
        line = f.readline()
        if not line:
            time.sleep(0.2)
            continue
        yield line


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eve", default=CFG["sensor"]["eve"])
    ap.add_argument("--replay", help="process an existing eve.json then exit")
    ap.add_argument("--window", type=int, default=CFG["sensor"]["window"], help="dedup window (seconds)")
    ap.add_argument("--dedup-by", choices=["src", "flow"], default=CFG["sensor"]["dedup_by"],
                    help="src: one incident per source (collapses a port scan); "
                         "flow: one per (src,dst_port,proto)")
    ap.add_argument("--limit", type=int, default=0, help="stop after N incidents (0 = no limit)")
    ap.add_argument("--enforce", action="store_true")
    ap.add_argument("--model", default=None)
    a = ap.parse_args()

    det = load_detector(ROOT / CFG["paths"]["live_bundle"])
    kb = KnowledgeBase(ROOT / CFG["paths"]["kb"]).load()
    analyst = Analyst(kb=kb, model=a.model or CFG["ollama"]["analyst_model"],
                      host=CFG["ollama"]["url"])
    r = CFG["responder"]
    responder = Responder(block_conf=r["block_conf"], ratelimit_conf=r["ratelimit_conf"],
                          escalate_after=r["escalate_after"],
                          enforce=a.enforce or r["enforce"], allowlist=r["allowlist"])

    path = a.replay or a.eve
    if not pathlib.Path(path).exists():
        raise SystemExit(f"eve.json not found: {path} (is Suricata running / is the path right?)")

    print(f"aegis sensor on {path}  [{'replay' if a.replay else 'live'}]"
          f"{'  [ENFORCING]' if a.enforce else '  [dry-run]'}  model={analyst.model}\n")

    seen = {}          # (src, dport, proto) -> last triage time
    flows = alerts = 0
    for line in follow(path, replay=bool(a.replay)):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event_type") != "flow":
            continue
        flows += 1

        core, meta = features_from_suricata(ev)
        if not scorable(meta):
            continue       # out of scope: multicast / broadcast / IPv6 link-local
        df = pd.DataFrame([vectorize(core)], columns=LIVE_FEATURES)
        Xs, proba, err, hit = det.detect(df)
        if not hit[0]:
            continue

        key = (meta["src_ip"] if a.dedup_by == "src"
               else (meta["src_ip"], meta["dest_port"], meta["proto"]))
        now = time.time()
        if key in seen and now - seen[key] < a.window:
            continue       # already triaged this source recently -> dedup
        seen[key] = now
        alerts += 1

        evidence = {"classifier_score": float(proba[0]),
                    "autoencoder_error": float(err[0]),
                    "predicted_family": det.family(Xs[0:1]),
                    "src_ip": meta["src_ip"], "dest_ip": meta["dest_ip"],
                    "dest_port": meta["dest_port"], "proto": meta["proto"],
                    "top_features": det.explain(Xs[0:1])}
        inc = analyst.triage(evidence)
        act = responder.decide(inc, source=meta["src_ip"])

        fam = (evidence["predicted_family"] or "-")[:7]
        print(f"{meta['src_ip']:<15} -> {str(meta['dest_ip']):<15}:{str(meta['dest_port']):<5} "
              f"{fam:<8} {inc.severity.value:<8} {inc.mitre_id}  conf={inc.confidence:.2f}  "
              f"-> {act['tier']:<10} {act['command'] or ''}")

        if a.limit and alerts >= a.limit:
            print(f"\n[reached --limit {a.limit}]")
            break

    print(f"\nprocessed {flows} flows, {alerts} incidents | "
          f"logs: incidents.jsonl, actions.jsonl")


if __name__ == "__main__":
    main()

