# Aegis — AI-Driven Network Detection & Response

Aegis is a self-hosted, AI-driven Network Detection & Response (NDR) pipeline. It ingests live network
flows from Suricata, detects attacks with a two-model core — a supervised classifier for known attack
families and an autoencoder (calibrated on the local network's own normal traffic) for unknown / zero-day
anomalies — and explains every detection with SHAP. A local LLM analyst (via Ollama), grounded in a
hybrid ATT&CK / runbook knowledge base, triages each detection into a validated incident with a MITRE
technique, severity, and recommended action. A graduated response engine applies a proportionate nftables
action (confidence-gated, allowlist-protected, auto-expiring), and — optionally — hands the incident to an
n8n SOAR workflow for enrichment, ticketing, and **human-approved** blocking.

Everything runs on your own machine with no cloud dependency. The core research finding: **modelling the
*local normal* generalises across networks where supervised detection does not.**

## Architecture

![Aegis architecture](docs/architecture.drawio2.png)

## How it works

1. **Sense** — Suricata watches the wire and writes flow records to `eve.json`. `live_features.py` turns
   each flow into a 32-feature vector (bytes/packets per direction, symmetry, rates, and a full TCP-flag
   decomposition) using one shared transform for both training and serving — no train/serve skew.
2. **Detect** — a RandomForest classifier flags known attack families; an autoencoder trained only on
   *normal* traffic flags anything that doesn't look normal (zero-day). A flow is an attack if either
   fires. SHAP explains which features triggered it, and a family classifier names the attack type.
3. **Reason** — the predicted family and SHAP evidence go to a local LLM (Ollama), which retrieves the
   matching ATT&CK technique and runbook from a hybrid (BM25 + embeddings) knowledge base and returns a
   schema-validated incident. A hallucinated MITRE id is rejected; if the LLM is unavailable it falls back
   to deterministic rule-based triage.
4. **Respond** — a confidence gate downgrades weak detections (the false-positive filter), repeat
   offenders climb an escalation ladder (state persisted in SQLite), an allowlist protects critical hosts,
   and the result is a graduated nftables action that **auto-expires** via a timeout set. Dry-run by
   default; incidents can also be dispatched to an n8n SOAR workflow for human-approved response.
5. **Learn** — every incident and action is logged as JSONL; `drift.py` watches for the detector going
   stale, `feedback.py` captures operator corrections, and `train_live.py --feedback` folds them back in.
   `baseline_calibrate.py` re-fits the anomaly model on the deployment network's own normal traffic.


[![Architecture diagram of anisbengaji/aegis](https://gitdiagram.com/anisbengaji/aegis/diagram.png)](https://gitdiagram.com/anisbengaji/aegis?utm_source=readme&utm_medium=picture)

## Repository layout

```
aegis_run.py            offline pipeline (CSV of flows)
aegis_sensor.py         live sensor (tails Suricata eve.json; workers, cache, metrics, SOAR dispatch)
aegis.toml              central configuration
src/                    live_features · detector · analyst · rag · respond · state · dispatch · control · metrics · config
scripts/                train_live · train_export · build_kb · baseline_calibrate · netflow_to_eve · report · drift · feedback
integrations/n8n/       importable SOAR workflow (enrich → TheHive → approval → block)
monitoring/             Prometheus + Grafana stack (auto-provisioned dashboard)
deploy/                 systemd unit + installer
tests/                  pytest suite
```

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ollama (this host or another) with the models pulled:
#   ollama pull qwen3:8b && ollama pull nomic-embed-text
export OLLAMA_URL=http://127.0.0.1:11434     # or edit aegis.toml
python scripts/build_kb.py                   # seed the knowledge base
```

### Offline (a CSV of flows)
```bash
python scripts/train_export.py               # trains on data/UNSW_NB15_training-set.csv
python aegis_run.py --limit 20
```

### Live (Suricata)
```bash
python scripts/train_live.py data/NF-UNSW-NB15-V2.parquet      # live detector (32 features)
sudo suricata -i eth0                                          # produce eve.json
python scripts/baseline_calibrate.py /var/log/suricata/eve.json   # learn local normal
sudo -E .venv/bin/python aegis_sensor.py --eve /var/log/suricata/eve.json
```

No Suricata? Replay labeled data as eve.json:
```bash
python scripts/netflow_to_eve.py data/NF-UNSW-NB15-V2.parquet 60
python aegis_sensor.py --replay data/eve_from_netflow.json
```

## Scale

Detection runs inline (fast, every flow); LLM triage runs on a pool of worker threads fed by a bounded
queue, and identical detections reuse a cached verdict instead of re-querying the model. Flagged flows are
deduplicated per source (or per flow) within a window, so one scan is one incident. On overload the queue
sheds load rather than backing up. Tunables: `workers`, `window`, `dedup_by` in `aegis.toml`.

## Response & enforcement safety

Actions are graduated — `monitor → alert → rate-limit → block` — and gated by confidence so a weak anomaly
can't trigger a block. Safety rails:

- **Allowlist** — listed hosts (gateway, DNS, management) are never blocked, only alerted.
- **Auto-expiry** — blocks use an nftables *timeout set*, so the kernel lifts every rule after `ttl`.
- **Rollback** — `aegis_sensor.py --rollback <ip|all>` and `--setup-firewall` for the one-time scaffold.
- **Dry-run by default** — nothing is enforced until `enforce = true` (or `--enforce`) with root.

## SOAR integration (n8n)

Incidents can be dispatched to an n8n workflow for human-in-the-loop response
(`integrations/n8n/aegis_ir.json`): webhook → enrich the source (GreyNoise) → create a TheHive alert →
post to Discord/Slack with an **approval form** → on *block*, call Aegis's token-guarded `/block` endpoint
to apply the firewall rule. The analyst decides severity; a human approves the enforcement. See
`integrations/n8n/README.md`.

## Observability

The sensor exposes Prometheus metrics (`:9109/metrics`): flows, incidents, actions by tier, cache hits,
drops, LLM fallbacks, triage-latency histogram, queue depth. `monitoring/` ships a one-command
Prometheus + Grafana stack with an auto-provisioned **Aegis NDR** dashboard.

## Deployment

`deploy/install.sh` installs the sensor as a systemd service bound to the checkout — starts on boot after
Suricata, auto-restarts on failure, logs to `journalctl -u aegis`.

## Evaluation

`scripts/report.py` measures the detector and the analyst against ground truth:

```bash
python scripts/report.py data/NF-UNSW-NB15-V2.parquet --sample 20000 --triage 100
```

### Results

Live detector on NF-UNSW-NB15-V2 (20,000 flows, ~4% attacks), 32 flow features:

| Component | Metric | Result |
|---|---|---|
| Detector | precision / recall / F1 | 0.75 / 0.98 / 0.85 |
| Detector | false-positive rate | 0.013 |
| Detector | ROC-AUC (classifier / autoencoder) | 0.999 / 0.955 |
| LLM analyst filter (qwen3:4b) | alert precision, before → after | 0.83 → 0.89 |
| LLM analyst filter | real attacks suppressed | 0 |
| LLM analyst | median triage latency | ~2.2 s |

Cross-network generalisation (train UNSW → test ToN-IoT):

| Model | ROC-AUC |
|---|---|
| Supervised classifier | 0.30 |
| **Autoencoder (local-normal)** | **0.85** |

The analyst raises alert precision while suppressing zero real attacks — the measured alert-fatigue
benefit. The cross-network result is the headline: supervised detection does not transfer between networks
(ROC-AUC ≈ random), while an autoencoder modelling local normal does — which is why Aegis calibrates the
anomaly model on the deployment network.

## Attacks detected

Known families (UNSW-NB15): reconnaissance, DoS, exploits, fuzzers, backdoors, generic, shellcode, worms,
analysis — each mapped to a MITRE ATT&CK technique. Unknown attacks are caught by the autoencoder as
deviations from normal. Aegis is a **flow-level** detector (volumes, rates, ports, durations, TCP flags),
so it complements, rather than replaces, Suricata's payload/signature inspection.

## Configuration

All tunables live in `aegis.toml`: Ollama URL/model, detector paths, response thresholds + allowlist +
TTL, persistent-state DB, dedup window, workers, metrics port, SOAR dispatch webhook, and the control
endpoint. CLI flags and the `OLLAMA_URL` / `ANALYST_MODEL` environment variables override it.

## Testing

```bash
pytest -q
```
Covers the incident schema (rejects hallucinated techniques), the response gate / escalation ladder /
allowlist / TTL rules, persistent escalation across restarts, the fallback, the knowledge-base lookup,
train/serve feature parity, the dispatcher, and the control-endpoint token check.

## Tech stack

Python · scikit-learn (RandomForest, MLPRegressor autoencoder) · SHAP · Ollama (local LLM) · rank-bm25 +
embeddings (hybrid RAG) · Suricata · nftables · SQLite · pydantic · Prometheus + Grafana · n8n · TheHive ·
Docker · systemd.

## Note on data & secrets

The UNSW-NB15 and NetFlow-V2 datasets are not included (size and license) — download them from their
official sources and place them under `data/`. Do **not** commit real secrets: keep webhook URLs and
tokens out of `aegis.toml` and `integrations/n8n/aegis_ir.json` in the repo (use placeholders), and add
runtime files (`*.db`, `*.jsonl`, `models/`, `data/`, `kb/`) to `.gitignore`.
