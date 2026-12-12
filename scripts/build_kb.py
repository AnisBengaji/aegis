"""Seed the Aegis knowledge base with a small ATT&CK / runbook corpus.

Run once from the project root:
    python scripts/build_kb.py

Extend later by pointing CORPUS at the real ATT&CK Enterprise JSON; the
store does not care how many documents it holds.
"""
import sys
import pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
from rag import KnowledgeBase  # noqa: E402

# Each doc names the UNSW-NB15 families it covers, so a retrieval query built
# from the predicted family matches the right technique.
CORPUS = [
    {"technique": "T1046", "title": "Network Service Discovery",
     "families": ["reconnaissance", "analysis"],
     "text": "Network Service Discovery (T1046) covers reconnaissance and analysis. "
             "An adversary probes many ports or hosts to map reachable services. "
             "Flow signature: one source touching many destination ports with tiny, "
             "short-lived connections and few bytes each. Runbook: rate-limit the "
             "source, then block if the scanning continues."},
    {"technique": "T1498", "title": "Network Denial of Service",
     "families": ["dos"],
     "text": "Network Denial of Service (T1498) covers the dos family. Flooding a "
             "target to exhaust bandwidth or connection state. Flow signature: very "
             "high packet or flow rate aimed at one destination, often from spoofed "
             "sources. Runbook: block the source, apply upstream rate limiting, page "
             "on-call."},
    {"technique": "T1190", "title": "Exploit Public-Facing Application",
     "families": ["exploits", "fuzzers"],
     "text": "Exploit Public-Facing Application (T1190) covers the exploits and "
             "fuzzers families. The attacker sends malformed or crafted input to a "
             "service to trigger a vulnerability or crash. Flow signature: anomalous "
             "payload sizes and protocol-state fields against a service port. "
             "Runbook: alert, virtual-patch or block the source, capture the payload."},
    {"technique": "T1210", "title": "Exploitation of Remote Services",
     "families": ["worms"],
     "text": "Exploitation of Remote Services (T1210) covers the worms family. A "
             "self-propagating attack exploits a remote service and spreads host to "
             "host. Flow signature: one host suddenly initiating the same exploit "
             "flow to many internal hosts. Runbook: isolate the host, block lateral "
             "movement, hand to incident response."},
    {"technique": "T1059", "title": "Command and Scripting Interpreter",
     "families": ["shellcode"],
     "text": "Command and Scripting Interpreter (T1059) covers the shellcode family. "
             "Delivered shellcode runs commands on the victim. Flow signature: a short "
             "exploit flow followed by an outbound connection carrying command output. "
             "Runbook: block the source, snapshot the host, escalate to IR."},
    {"technique": "T1071", "title": "Application Layer Protocol (C2)",
     "families": ["backdoor", "generic"],
     "text": "Application Layer Protocol (T1071) covers the backdoor and generic "
             "command-and-control families. C2 is hidden inside normal-looking web or "
             "DNS traffic. Flow signature: periodic small outbound requests to one host "
             "with machine-regular timing. Runbook: alert, enrich with threat intel, "
             "block on confirmation."},
    {"technique": "T1110", "title": "Brute Force",
     "families": ["bruteforce"],
     "text": "Brute Force (T1110): repeated authentication attempts against a service "
             "such as SSH, RDP or an HTTP login. Flow signature: many short connections "
             "to one service port from one source with regular timing. Runbook: lock "
             "the source, block after a threshold, alert."},
    {"technique": "T1048", "title": "Exfiltration Over Alternative Protocol",
     "families": ["exfiltration"],
     "text": "Exfiltration Over Alternative Protocol (T1048): data leaves over a "
             "protocol not normally used to carry it, for example large DNS or ICMP "
             "volumes. Flow signature: outbound byte volume far above baseline on an "
             "unusual protocol. Runbook: block the destination, capture the session, "
             "escalate."},
    {"technique": "T1041", "title": "Exfiltration Over C2 Channel",
     "families": ["exfiltration"],
     "text": "Exfiltration Over C2 Channel (T1041): stolen data is sent back through "
             "the same channel used for command and control. Flow signature: steady "
             "outbound flows to a single external host over a long period. Runbook: "
             "block the host, hunt for the implant, hand to incident response."},
]

if __name__ == "__main__":
    kb = KnowledgeBase("kb").build(CORPUS)
    kb.save()
    state = "on" if kb.emb is not None else "OFF (BM25 only - is Ollama running?)"
    print(f"built kb with {len(CORPUS)} docs at ./kb ; embeddings {state}")
