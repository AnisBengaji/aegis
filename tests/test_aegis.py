"""Unit tests for Aegis core logic (no Ollama, no dataset required)."""
import sys
import pathlib
import numpy as np
import pandas as pd
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from analyst import Incident, Analyst, FAMILY_TO_MITRE, _query_from
from respond import Responder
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
    # a TCP flow described in both schemas must vectorize identically
    nf = {"protocol": 6, "l4_dst_port": 443, "flow_duration_milliseconds": 2000,
          "in_bytes": 800, "out_bytes": 1500, "in_pkts": 8, "out_pkts": 10, "tcp_flags": 24}
    suri = {"proto": "TCP", "dest_port": 443,
            "flow": {"age": 2.0, "bytes_toserver": 800, "bytes_toclient": 1500,
                     "pkts_toserver": 8, "pkts_toclient": 10},
            "tcp": {"tcp_flags": "18"}}  # 0x18 = 24
    v_nf = vectorize(features_from_netflow(nf))
    v_su = vectorize(features_from_suricata(suri)[0])
    assert v_nf == v_su


# ---- config ----------------------------------------------------------------
def test_config_defaults_and_shape():
    cfg = config.load(path="/does/not/exist.toml")
    assert cfg["responder"]["block_conf"] == 0.80
    assert cfg["sensor"]["dedup_by"] == "src"
    assert "allowlist" in cfg["responder"]

