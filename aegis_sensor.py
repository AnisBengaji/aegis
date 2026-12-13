"""Aegis live sensor: tail Suricata's eve.json and run the full pipeline on
real flows -> detect -> explain -> triage (LLM) -> graduated response.

    export OLLAMA_URL=http://192.168.233.1:11434
    sudo suricata -i eth0            # produces /var/log/suricata/eve.json
    python aegis_sensor.py                         # follow live
    python aegis_sensor.py --replay data/eve.json  # process an existing file, then exit
    python aegis_sensor.py --enforce               # actually apply nftables rules
    python aegis_sensor.py --setup-firewall        # print the one-time nft scaffold
    python aegis_sensor.py --rollback 1.2.3.4      # lift a block (or 'all')

Detection runs inline (fast, every flow); triage (the slow LLM step) runs on a
pool of worker threads fed by a bounded queue, and identical detections reuse a
cached verdict instead of re-asking the model. Flagged flows are deduped per
source (or per flow) within --window seconds so one scan is one incident.
"""
import argparse
import ipaddress
import json
import pathlib
import queue
import sys
import threading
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
from respond import Responder, SETUP_COMMANDS, rollback_commands
from config import load as load_config
from dispatch import Dispatcher
import control
import metrics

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


def signature(ev):
    """Cache key: similar detections share a verdict without re-asking the LLM."""
    feats = tuple(sorted(f.get("feature", "") for f in ev.get("top_features", [])))
    return (ev.get("predicted_family"), round(ev.get("classifier_score", 0.0), 1),
            ev.get("proto"), int(ev.get("dest_port") or 0) // 1024, feats)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eve", default=CFG["sensor"]["eve"])
    ap.add_argument("--replay", help="process an existing eve.json then exit")
    ap.add_argument("--window", type=int, default=CFG["sensor"]["window"], help="dedup window (seconds)")
    ap.add_argument("--dedup-by", choices=["src", "flow"], default=CFG["sensor"]["dedup_by"],
                    help="src: one incident per source (collapses a port scan); "
                         "flow: one per (src,dst_port,proto)")
    ap.add_argument("--workers", type=int, default=CFG["sensor"]["workers"],
                    help="parallel LLM triage workers")
    ap.add_argument("--limit", type=int, default=0, help="stop after N incidents (0 = no limit)")
    ap.add_argument("--enforce", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--setup-firewall", action="store_true",
                    help="print the one-time nftables scaffold and exit")
    ap.add_argument("--rollback", metavar="SRC|all",
                    help="print commands to lift a block for a source (or all) and exit")
    ap.add_argument("--no-metrics", action="store_true", help="disable the Prometheus endpoint")
    ap.add_argument("--metrics-port", type=int, default=CFG["metrics"]["port"])
    a = ap.parse_args()

    if a.setup_firewall:
        print("# run once as root (pipe to `sudo sh`):")
        print("\n".join(SETUP_COMMANDS))
        return
    if a.rollback:
        print("\n".join(rollback_commands(a.rollback)))
        return

    det = load_detector(ROOT / CFG["paths"]["live_bundle"])
    kb = KnowledgeBase(ROOT / CFG["paths"]["kb"]).load()
    analyst = Analyst(kb=kb, model=a.model or CFG["ollama"]["analyst_model"],
                      host=CFG["ollama"]["url"])
    r = CFG["responder"]
    responder = Responder(block_conf=r["block_conf"], ratelimit_conf=r["ratelimit_conf"],
                          escalate_after=r["escalate_after"], ttl=r["ttl"],
                          enforce=a.enforce or r["enforce"], allowlist=r["allowlist"],
                          state=r.get("state") or None, offence_window=r.get("offence_window", 86400))

    path = a.replay or a.eve
    if not pathlib.Path(path).exists():
        raise SystemExit(f"eve.json not found: {path} (is Suricata running / is the path right?)")

    dispatcher = Dispatcher(CFG["dispatch"]["webhook"], CFG["dispatch"]["token"])

    ctl = CFG["control"]
    if ctl["enabled"]:
        control.make_server(ctl["port"], ctl["token"],
                            on_block=lambda s, ttl: responder.apply_block(s, ttl),
                            on_unblock=lambda s: responder.apply_unblock(s))

    metrics_on = False
    if CFG["metrics"]["enabled"] and not a.no_metrics:
        metrics_on = metrics.start(a.metrics_port)

    print(f"aegis sensor on {path}  [{'replay' if a.replay else 'live'}]"
          f"{'  [ENFORCING]' if (a.enforce or r['enforce']) else '  [dry-run]'}  "
          f"model={analyst.model}  workers={a.workers}  "
          f"metrics={'http://:' + str(a.metrics_port) + '/metrics' if metrics_on else 'off'}\n")

    q = queue.Queue(maxsize=1000)
    cache, cache_lock = {}, threading.Lock()
    counts = {"alerts": 0, "cached": 0, "dropped": 0}
    counts_lock = threading.Lock()
    stop = threading.Event()

    def worker():
        while not stop.is_set():
            try:
                ev = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if ev is None:
                q.task_done()
                return
            ev, vector = ev                          # (evidence, feature vector)
            sig = signature(ev)
            with cache_lock:
                inc = cache.get(sig)
                hit = inc is not None
            if hit:
                metrics.CACHE_HITS.inc()
            else:
                # vector is logged (for the retrain loop) but not sent to the LLM
                t0 = time.time()
                inc = analyst.triage(ev, log_extra={"vector": vector})
                metrics.TRIAGE.observe(time.time() - t0)
                with cache_lock:
                    cache[sig] = inc
            act = responder.decide(inc, source=ev["src_ip"])
            metrics.INCIDENTS.inc()
            metrics.ACTIONS.labels(act["tier"]).inc()
            metrics.FAMILY.labels(ev.get("predicted_family") or "-").inc()
            if "Rule-based triage" in inc.summary:
                metrics.FALLBACK.inc()
            metrics.QUEUE.set(q.qsize())
            dispatcher.send({"ts": act["ts"], "src_ip": ev["src_ip"], "dest_ip": ev["dest_ip"],
                             "dest_port": ev["dest_port"], "proto": ev["proto"],
                             "family": ev.get("predicted_family"),
                             "severity": inc.severity.value, "mitre_id": inc.mitre_id,
                             "recommended_action": inc.recommended_action.value,
                             "confidence": inc.confidence, "tier": act["tier"],
                             "summary": inc.summary})
            with counts_lock:
                if hit:
                    counts["cached"] += 1
            fam = (ev.get("predicted_family") or "-")[:7]
            tag = "cache" if hit else "     "
            print(f"[{tag}] {ev['src_ip']:<15} -> {str(ev['dest_ip']):<15}:{str(ev['dest_port']):<5} "
                  f"{fam:<8} {inc.severity.value:<8} {inc.mitre_id}  conf={inc.confidence:.2f}  "
                  f"-> {act['tier']:<10} {act['command'] or ''}")
            q.task_done()

    workers = [threading.Thread(target=worker, daemon=True) for _ in range(max(1, a.workers))]
    for w in workers:
        w.start()

    seen = {}
    flows = 0
    try:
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
            metrics.FLOWS.inc()

            core, meta = features_from_suricata(ev)
            if not scorable(meta):
                continue
            vec = vectorize(core)
            df = pd.DataFrame([vec], columns=LIVE_FEATURES)
            Xs, proba, err, hit = det.detect(df)
            if not hit[0]:
                continue

            key = (meta["src_ip"] if a.dedup_by == "src"
                   else (meta["src_ip"], meta["dest_port"], meta["proto"]))
            now = time.time()
            if key in seen and now - seen[key] < a.window:
                continue
            seen[key] = now

            evidence = {"classifier_score": float(proba[0]),
                        "autoencoder_error": float(err[0]),
                        "predicted_family": det.family(Xs[0:1]),
                        "src_ip": meta["src_ip"], "dest_ip": meta["dest_ip"],
                        "dest_port": meta["dest_port"], "proto": meta["proto"],
                        "top_features": det.explain(Xs[0:1])}
            try:
                q.put_nowait((evidence, vec))       # hand off to a worker (non-blocking)
                metrics.QUEUE.set(q.qsize())
                with counts_lock:
                    counts["alerts"] += 1
            except queue.Full:
                metrics.DROPPED.inc()
                with counts_lock:
                    counts["dropped"] += 1          # backpressure: workers behind, shed load

            if a.limit and counts["alerts"] >= a.limit:
                break
    except KeyboardInterrupt:
        pass

    q.join()                                        # wait for queued triages to finish
    stop.set()
    for _ in workers:
        try:
            q.put_nowait(None)
        except queue.Full:
            pass

    print(f"\nprocessed {flows} flows | {counts['alerts']} incidents "
          f"({counts['cached']} from cache) | {counts['dropped']} dropped (overload) | "
          f"logs: incidents.jsonl, actions.jsonl")


if __name__ == "__main__":
    main()
