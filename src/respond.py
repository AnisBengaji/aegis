"""Aegis graduated response engine.

Maps a triaged Incident to a concrete response tier, applying a confidence
gate that downgrades weak detections (the false-positive / alert-fatigue
filter) and an optional stateful escalation ladder per source. Enforcement
commands are generated for nftables but NOT executed unless enforce=True on a
real sensor; by default the engine is dry-run and only logs what it WOULD do.
"""
from __future__ import annotations
import json
import datetime
import pathlib
import subprocess

# response tiers, increasing in how aggressive the action is
TIERS = ["monitor", "alert", "rate-limit", "block"]


class Responder:
    def __init__(self, block_conf=0.80, ratelimit_conf=0.60,
                 escalate_after=3, enforce=False, allowlist=None, log="actions.jsonl"):
        self.block_conf = block_conf            # min confidence to actually block
        self.ratelimit_conf = ratelimit_conf    # min confidence to rate-limit
        self.escalate_after = escalate_after     # repeat offences before forcing a block
        self.enforce = enforce                    # False = dry-run (generate, don't run)
        self.allowlist = set(allowlist or [])     # sources that must never be blocked
        self.log = pathlib.Path(log)
        self._offences = {}                       # source -> count of prior actions

    def _gate(self, incident):
        """Downgrade the analyst's recommended action when confidence is low.
        This is the false-positive filter: a weak anomaly cannot cause a block.
        Action is driven by recommended_action (not the technique id) so that a
        fallback verdict with the LLM down still acts on a strong detection."""
        want = incident.recommended_action.value
        conf = incident.confidence
        if want == "block" and conf < self.block_conf:
            want = "rate-limit"
        if want == "rate-limit" and conf < self.ratelimit_conf:
            want = "alert"
        # a critical verdict is never silently dropped below an alert
        if incident.severity.value == "critical" and TIERS.index(want) < TIERS.index("alert"):
            want = "alert"
        return want

    def _escalate(self, tier, source):
        """Repeat offenders climb the ladder: enough alerts/limits -> block."""
        if source is None or tier not in ("alert", "rate-limit"):
            return tier
        self._offences[source] = self._offences.get(source, 0) + 1
        if self._offences[source] >= self.escalate_after:
            return "block"
        return tier

    def _nft(self, tier, source):
        src = source or "<src-ip>"
        if tier == "block":
            return f"nft add rule inet aegis input ip saddr {src} drop"
        if tier == "rate-limit":
            return (f"nft add rule inet aegis input ip saddr {src} "
                    f"limit rate 10/second burst 20 packets accept")
        return None   # monitor / alert take no firewall action

    def decide(self, incident, source=None):
        tier = self._escalate(self._gate(incident), source)
        allowlisted = source in self.allowlist
        if allowlisted and tier in ("rate-limit", "block"):
            tier = "alert"              # protected host: never blocked, only alerted
        cmd = self._nft(tier, source)
        action = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                  "source": source, "tier": tier,
                  "severity": incident.severity.value,
                  "mitre_id": incident.mitre_id,
                  "confidence": incident.confidence,
                  "allowlisted": allowlisted,
                  "enforced": False, "command": cmd}
        if cmd and self.enforce:
            try:
                subprocess.run(cmd.split(), check=True, capture_output=True)
                action["enforced"] = True
            except Exception as e:
                action["error"] = f"{type(e).__name__}: {e}"
        with self.log.open("a") as f:
            f.write(json.dumps(action) + "\n")
        return action

