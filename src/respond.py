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
import threading

# response tiers, increasing in how aggressive the action is
TIERS = ["monitor", "alert", "rate-limit", "block"]

# one-time firewall scaffold: timeout-enabled sets mean the KERNEL expires rules,
# so a block or rate-limit auto-lifts after its TTL with nothing to track.
SETUP_COMMANDS = [
    "nft add table inet aegis",
    "nft add set inet aegis blocked { type ipv4_addr\\; flags timeout\\; }",
    "nft add set inet aegis limited { type ipv4_addr\\; flags timeout\\; }",
    "nft add chain inet aegis input { type filter hook input priority 0\\; policy accept\\; }",
    "nft add rule inet aegis input ip saddr @blocked drop",
    "nft add rule inet aegis input ip saddr @limited limit rate over 10/second drop",
]


def rollback_commands(source=None):
    """Commands to lift a block: one source, or everything ('all'/None)."""
    if source and source != "all":
        return [f"nft delete element inet aegis blocked {{ {source} }}",
                f"nft delete element inet aegis limited {{ {source} }}"]
    return ["nft flush set inet aegis blocked", "nft flush set inet aegis limited"]


class Responder:
    def __init__(self, block_conf=0.80, ratelimit_conf=0.60, escalate_after=3,
                 enforce=False, allowlist=None, ttl=3600, state=None,
                 offence_window=86400, log="actions.jsonl"):
        self.block_conf = block_conf            # min confidence to actually block
        self.ratelimit_conf = ratelimit_conf    # min confidence to rate-limit
        self.escalate_after = escalate_after     # repeat offences before forcing a block
        self.enforce = enforce                    # False = dry-run (generate, don't run)
        self.allowlist = set(allowlist or [])     # sources that must never be blocked
        self.ttl = int(ttl)                       # seconds a rule lives before auto-expiry
        self.offence_window = int(offence_window)  # offences older than this decay
        self.log = pathlib.Path(log)
        self._offences = {}                       # in-memory fallback when no state store
        self._store = None
        if state:
            from state import StateStore
            self._store = StateStore(state)       # persistent across restarts
        self._lock = threading.Lock()             # decide() is called from worker threads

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
        if self._store is not None:
            n = self._store.bump(source, self.offence_window)
        else:
            self._offences[source] = self._offences.get(source, 0) + 1
            n = self._offences[source]
        return "block" if n >= self.escalate_after else tier

    def _run(self, cmd):
        try:
            subprocess.run(cmd, shell=True, check=True, capture_output=True)
            return True
        except Exception:
            return False

    def apply_block(self, source, ttl=None):
        """Apply a block now (explicit, human-approved via the workflow)."""
        ttl = int(ttl or self.ttl)
        return self._run(f"nft add element inet aegis blocked {{ {source} timeout {ttl}s }}")

    def apply_unblock(self, source):
        return self._run(f"nft delete element inet aegis blocked {{ {source} }}")

    def _nft(self, tier, source):
        """Add the source to a timeout set; the kernel removes it after ttl."""
        src = source or "<src-ip>"
        if tier == "block":
            return f"nft add element inet aegis blocked {{ {src} timeout {self.ttl}s }}"
        if tier == "rate-limit":
            return f"nft add element inet aegis limited {{ {src} timeout {self.ttl}s }}"
        return None   # monitor / alert take no firewall action

    def decide(self, incident, source=None):
        with self._lock:
            tier = self._escalate(self._gate(incident), source)
            allowlisted = source in self.allowlist
            if allowlisted and tier in ("rate-limit", "block"):
                tier = "alert"          # protected host: never blocked, only alerted
            cmd = self._nft(tier, source)
            action = {"ts": datetime.datetime.now().isoformat(timespec="seconds"),
                      "source": source, "tier": tier,
                      "severity": incident.severity.value,
                      "mitre_id": incident.mitre_id,
                      "confidence": incident.confidence,
                      "allowlisted": allowlisted, "ttl": self.ttl,
                      "enforced": False, "command": cmd}
            if cmd and self.enforce:
                try:
                    subprocess.run(cmd, shell=True, check=True, capture_output=True)
                    action["enforced"] = True
                except Exception as e:
                    action["error"] = f"{type(e).__name__}: {e}"
            with self.log.open("a") as f:
                f.write(json.dumps(action) + "\n")
            return action
