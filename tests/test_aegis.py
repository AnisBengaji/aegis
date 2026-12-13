"""Unit tests for Aegis core logic (no Ollama, no dataset required)."""
import sys
import pathlib
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from analyst import Incident, Analyst, FAMILY_TO_MITRE, _query_from
from respond import Responder, rollback_commands
from rag import KnowledgeBase
from live_features import features_from_netflow, features_from_suricata, vectorize, LIVE_FEATURES
import config


def mk(sev="high", act="block", conf=0.9, mid="T1046"):
    return Incident(severity=sev, attack_type="x", mitre_id=mid,
                    recommended_action=act, confidence=conf, summary="s")


# ---- incident schema -------------------------------------------------------
def test_incident_rejects_unknown_mitre():
    with pytest.raises(Exception):
        mk(mid="T9999")


def test_incident_clamps_confidence():
    assert mk(conf=5.0).confidence == 1.0
    assert mk(conf=-2.0).confidence == 0.0


# ---- responder gate / ladder / allowlist -----------------------------------
def test_gate_downgrades_lowconf_block():
    r = Responder(log="/tmp/_a.jsonl")
    assert r.decide(mk("high", "block", 0.55))["tier"] == "alert"   # 0.55<0.6
    assert r.decide(mk("critical", "block", 0.97))["tier"] == "block"


def test_monitor_recommendation_stays_monitor():
    r = Responder(log="/tmp/_a.jsonl")
    assert r.decide(mk("low", "monitor", 0.9))["tier"] == "monitor"


def test_escalation_ladder():
    r = Responder(escalate_after=3, log="/tmp/_a.jsonl")
    tiers = [r.decide(mk("medium", "rate-limit", 0.7), source="1.2.3.4")["tier"]
             for _ in range(4)]
    assert tiers == ["rate-limit", "rate-limit", "block", "block"]


def test_allowlist_never_blocks():
    r = Responder(allowlist=["9.9.9.9"], log="/tmp/_a.jsonl")
    act = r.decide(mk("critical", "block", 0.99), source="9.9.9.9")
    assert act["tier"] == "alert" and act["command"] is None and act["allowlisted"]


def test_block_uses_timeout_set():
    r = Responder(ttl=60, log="/tmp/_a.jsonl")
    cmd = r.decide(mk("critical", "block", 0.99), source="5.5.5.5")["command"]
    assert "add element inet aegis blocked" in cmd and "timeout 60s" in cmd and "5.5.5.5" in cmd


def test_rollback_commands():
    one = rollback_commands("1.2.3.4")
    assert any("delete element" in c and "1.2.3.4" in c for c in one)
    assert all("flush set" in c for c in rollback_commands("all"))


def test_state_store_persists_and_decays(tmp_path):
    from state import StateStore
    db = str(tmp_path / "s.db")
    s = StateStore(db)
    assert s.bump("x", 1000) == 1
    assert s.bump("x", 1000) == 2
    del s
    s2 = StateStore(db)                      # reopen: count survived the restart
    assert s2.bump("x", 1000) == 3
    assert s2.bump("x", 0) == 1              # window elapsed -> ladder resets


def test_persistent_escalation_survives_restart(tmp_path):
    db = str(tmp_path / "r.db")
    log = str(tmp_path / "a.jsonl")
    r = Responder(escalate_after=3, state=db, log=log)
    tiers = [r.decide(mk("medium", "rate-limit", 0.7), source="7.7.7.7")["tier"] for _ in range(3)]
    assert tiers == ["rate-limit", "rate-limit", "block"]
    r2 = Responder(escalate_after=3, state=db, log=log)   # fresh process, same db
    assert r2.decide(mk("medium", "rate-limit", 0.7), source="7.7.7.7")["tier"] == "block"


def test_cache_signature_groups_similar_detections():
    import aegis_sensor
    a = {"predicted_family": "dos", "classifier_score": 0.97, "proto": "udp",
         "dest_port": 53, "top_features": [{"feature": "pkts_per_ms"}, {"feature": "f_syn"}]}
    b = dict(a, classifier_score=0.99, dest_port=80)   # same family/bucket/features, 0.9x
    c = dict(a, predicted_family="reconnaissance")      # different family
    assert aegis_sensor.signature(a) == aegis_sensor.signature(b)
    assert aegis_sensor.signature(a) != aegis_sensor.signature(c)


# ---- analyst fallback + query ----------------------------------------------
def test_fallback_uses_family_map():
    a = Analyst(kb=None, log="/tmp/_i.jsonl")
    inc = a._fallback({"classifier_score": 0.95, "predicted_family": "dos"})
    assert inc.mitre_id == FAMILY_TO_MITRE["dos"] == "T1498"
    assert inc.recommended_action.value == "block"


def test_fallback_benign_monitors():
    a = Analyst(kb=None, log="/tmp/_i.jsonl")
    inc = a._fallback({"classifier_score": 0.9, "predicted_family": "normal"})
    assert inc.mitre_id == "T0000" and inc.recommended_action.value == "monitor"


def test_query_includes_family():
    assert _query_from({"predicted_family": "dos", "top_features": []}).startswith("dos")


# ---- knowledge base family lookup ------------------------------------------
def test_kb_by_family():
    kb = KnowledgeBase()
    kb.docs = [{"technique": "T1498", "families": ["dos"], "text": "x"},
               {"technique": "T1046", "families": ["reconnaissance"], "text": "y"}]
    assert kb.by_family("dos")[0]["technique"] == "T1498"
    assert kb.by_family("normal") == []


# ---- live feature parity (train == serve) ----------------------------------
def test_feature_keys_are_stable():
    assert list(vectorize(features_from_netflow({})).keys()) == LIVE_FEATURES


def test_netflow_and_suricata_agree():
    # a TCP flow described in both schemas must vectorize identically,
    # including the directional TCP flags
    nf = {"protocol": 6, "l4_dst_port": 443, "flow_duration_milliseconds": 2000,
          "in_bytes": 800, "out_bytes": 1500, "in_pkts": 8, "out_pkts": 10,
          "tcp_flags": 24, "client_tcp_flags": 26, "server_tcp_flags": 18}
    suri = {"proto": "TCP", "dest_port": 443,
            "flow": {"age": 2.0, "bytes_toserver": 800, "bytes_toclient": 1500,
                     "pkts_toserver": 8, "pkts_toclient": 10},
            "tcp": {"tcp_flags": "18", "tcp_flags_ts": "1a", "tcp_flags_tc": "12"}}
    v_nf = vectorize(features_from_netflow(nf))
    v_su = vectorize(features_from_suricata(suri)[0])
    assert v_nf == v_su


def test_flag_decomposition_separates_scan_from_handshake():
    # SYN-only, one-way, no response  ->  looks like a scan
    scan = vectorize(features_from_netflow(
        {"protocol": 6, "in_pkts": 2, "out_pkts": 0, "in_bytes": 120, "out_bytes": 0,
         "client_tcp_flags": 2, "server_tcp_flags": 0, "tcp_flags": 2}))
    # full handshake, two-way  ->  looks normal
    normal = vectorize(features_from_netflow(
        {"protocol": 6, "in_pkts": 8, "out_pkts": 10, "in_bytes": 800, "out_bytes": 1500,
         "client_tcp_flags": 26, "server_tcp_flags": 18, "tcp_flags": 24}))
    assert scan["c_syn"] == 1.0 and scan["s_ack"] == 0.0 and scan["pkt_symmetry"] > 0.6
    assert normal["s_ack"] == 1.0 and abs(normal["pkt_symmetry"]) < 0.2


# ---- config ----------------------------------------------------------------
def test_config_defaults_and_shape():
    cfg = config.load(path="/does/not/exist.toml")
    assert cfg["responder"]["block_conf"] == 0.80
    assert cfg["sensor"]["dedup_by"] == "src"
    assert "allowlist" in cfg["responder"]
    assert cfg["control"]["port"] == 9110 and cfg["dispatch"]["webhook"] == ""


def test_dispatcher_noop_without_url():
    from dispatch import Dispatcher
    assert Dispatcher(url="").send({"x": 1}) is False     # no webhook -> no-op, no crash


def test_control_requires_token():
    import json as _json, urllib.request, urllib.error, control
    seen = {}
    srv = control.make_server(0, "secret",
                              on_block=lambda s, ttl: seen.update(block=s) or True,
                              on_unblock=lambda s: True)
    port = srv.socket.getsockname()[1]

    def post(tok):
        req = urllib.request.Request(f"http://127.0.0.1:{port}/block",
                                     data=_json.dumps({"source": "1.2.3.4"}).encode(),
                                     headers={"Content-Type": "application/json",
                                              **({"X-Aegis-Token": tok} if tok else {})})
        try:
            return urllib.request.urlopen(req, timeout=3).status
        except urllib.error.HTTPError as e:
            return e.code

    assert post("wrong") == 401 and "block" not in seen          # bad token rejected
    assert post("secret") == 200 and seen.get("block") == "1.2.3.4"   # good token acts
    srv.shutdown()
