"""Aegis LLM SOC-analyst.

Turns one ML detection into a validated incident, grounded in retrieved
ATT&CK / runbook knowledge, with a deterministic fallback when the LLM is
unavailable or returns something that fails validation.
"""
from __future__ import annotations
import os
import json
import datetime
import pathlib
import threading
from enum import Enum
import requests
from pydantic import BaseModel, field_validator


def _ollama():
    return os.environ.get("OLLAMA_URL", "http://localhost:11434")

# controlled ATT&CK vocabulary: the model must choose an id from this set
MITRE = {
    "T1046": "Network Service Discovery",
    "T1498": "Network Denial of Service",
    "T1190": "Exploit Public-Facing Application",
    "T1210": "Exploitation of Remote Services",
    "T1059": "Command and Scripting Interpreter",
    "T1071": "Application Layer Protocol (C2)",
    "T1110": "Brute Force",
    "T1048": "Exfiltration Over Alternative Protocol",
    "T1041": "Exfiltration Over C2 Channel",
    "T0000": "Benign / No technique",
}

# UNSW-NB15 attack families -> the technique we expect (heuristic, documented)
FAMILY_TO_MITRE = {
    "normal": "T0000",
    "reconnaissance": "T1046",
    "analysis": "T1046",
    "dos": "T1498",
    "exploits": "T1190",
    "fuzzers": "T1190",
    "worms": "T1210",
    "shellcode": "T1059",
    "backdoor": "T1071",
    "generic": "T1071",
}


class Severity(str, Enum):
    low = "low"; medium = "medium"; high = "high"; critical = "critical"


class Action(str, Enum):
    monitor = "monitor"; alert = "alert"; rate_limit = "rate-limit"; block = "block"


class Incident(BaseModel):
    severity: Severity
    attack_type: str
    mitre_id: str
    recommended_action: Action
    confidence: float
    summary: str

    @field_validator("mitre_id")
    @classmethod
    def known(cls, v):
        if v not in MITRE:
            raise ValueError(f"unknown technique {v}")
        return v

    @field_validator("confidence")
    @classmethod
    def clamp(cls, v):
        return max(0.0, min(1.0, float(v)))


def _query_from(ev):
    fam = ev.get("predicted_family", "")
    feats = " ".join(f.get("feature", "") for f in ev.get("top_features", []))
    return f"{fam} {feats}".strip()


# JSON schema handed to Ollama so decoding is constrained to valid, complete output
RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        "severity": {"type": "string", "enum": ["low", "medium", "high", "critical"]},
        "attack_type": {"type": "string"},
        "mitre_id": {"type": "string", "enum": list(MITRE.keys())},
        "recommended_action": {"type": "string",
                               "enum": ["monitor", "alert", "rate-limit", "block"]},
        "confidence": {"type": "number"},
        "summary": {"type": "string"},
    },
    "required": ["severity", "attack_type", "mitre_id",
                 "recommended_action", "confidence", "summary"],
}


class Analyst:
    def __init__(self, kb=None, model=None, host=None,
                 log="incidents.jsonl"):
        self.kb = kb
        self.model = model or os.environ.get("ANALYST_MODEL", "qwen3:8b")
        self.host = host or _ollama()
        self.log = pathlib.Path(log)
        self._loglock = threading.Lock()
        self.techs = "\n".join(f"  {k}: {v}" for k, v in MITRE.items())

    def _system(self, context):
        return (
            "You are a SOC analyst triaging ONE network-flow alert from an ML IDS.\n"
            f"Pick mitre_id ONLY from this list (use T0000 if the flow is benign):\n{self.techs}\n\n"
            "The evidence includes the detector's ML family guess (predicted_family) and its "
            "confidence score. Treat the family as a strong hint for the technique, but if the "
            "evidence looks like normal traffic, say so and use T0000.\n\n"
            f"Reference knowledge (use it to reason; do not quote it):\n{context}\n\n"
            "Return ONLY a JSON object with keys: severity, attack_type, mitre_id, "
            "recommended_action, confidence, summary. Judge only from the evidence "
            "given. /no_think")

    def _ask(self, ev, context):
        r = requests.post(f"{self.host}/api/chat", timeout=120, json={
            "model": self.model, "stream": False,
            "format": RESPONSE_SCHEMA,   # schema-constrained decoding
            "think": False,              # qwen3: no reasoning tokens
            "options": {"temperature": 0},
            "messages": [{"role": "system", "content": self._system(context)},
                         {"role": "user",
                          "content": "Evidence:\n" + json.dumps(ev, indent=2)}]})
        r.raise_for_status()
        content = (r.json().get("message", {}) or {}).get("content", "")
        if not content.strip():
            raise ValueError("empty model response")
        return json.loads(content)

    def _fallback(self, ev):
        s = ev.get("classifier_score", 0.5)
        fam = ev.get("predicted_family")
        mid = FAMILY_TO_MITRE.get(fam, "T0000")
        if mid == "T0000":
            action, sev = "monitor", "low"
        else:
            action = "block" if s > 0.9 else "alert"
            sev = "critical" if s > 0.95 else "high" if s > 0.8 else "medium"
        return Incident(
            severity=sev,
            attack_type=(fam or "unclassified anomaly"),
            mitre_id=mid,
            recommended_action=action,
            confidence=round(s, 2),
            summary="Rule-based triage from detector score + family (LLM output unavailable or invalid).")

    def triage(self, ev, log_extra=None):
        hits = []
        if self.kb:
            # authoritative family doc first, then hybrid-retrieved extras
            cand = self.kb.by_family(ev.get("predicted_family")) + self.kb.retrieve(_query_from(ev))
            seen = set()
            for h in cand:
                if h["technique"] not in seen:
                    seen.add(h["technique"])
                    hits.append(h)
            hits = hits[:3]
        context = "\n".join(f"- {h['text']}" for h in hits) or "(none)"
        try:
            inc = Incident(**self._ask(ev, context))
        except Exception as e:
            inc = self._fallback(ev)
            inc.summary += f" ({type(e).__name__})"
        rec = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
               "evidence": ev,
               "retrieved": [h.get("technique") for h in hits],
               "incident": inc.model_dump()}
        if log_extra:
            rec.update(log_extra)          # e.g. the feature vector, for the retrain loop
        with self._loglock, self.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return inc
