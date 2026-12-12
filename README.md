# Aegis — AI-Driven Network Detection & Response

Aegis is a self-hosted, AI-driven Network Detection & Response (NDR) pipeline. It ingests live network
flows from Suricata, detects attacks with a two-model core — a supervised classifier for known attack
families and an autoencoder (trained on the local network's own normal traffic) for unknown / zero-day
anomalies — and explains every detection with SHAP. A local LLM analyst (via Ollama), grounded in a
hybrid ATT&CK / runbook knowledge base, triages each detection into a validated incident with a MITRE
technique, severity, and recommended action. A graduated response engine then applies a proportionate
nftables action, with a confidence gate that filters false positives and an allowlist that protects
critical hosts.

Everything runs on your own machine with no cloud dependency. The core research finding: **modelling the
*local normal* generalises across networks where supervised detection does not.**

## Architecture

```mermaid
flowchart TB
    subgraph L1["1 · SENSE"]
        A[Network traffic] --> B[Suricata]
        B --> C[eve.json flows]
        C --> D["Feature extraction<br/>(live_features.py)"]
    end
    subgraph L2["2 · DETECT"]
        D --> E["Classifier<br/>known attack families"]
        D --> F["Autoencoder<br/>anomaly / zero-day<br/>calibrated on local normal"]
        E --> G{Attack?}
        F --> G
        G -->|yes| H["SHAP explanation<br/>+ family prediction"]
    end
    subgraph L3["3 · REASON"]
        H --> I["Hybrid RAG<br/>ATT&CK + runbooks"]
        I --> J["LLM analyst · Ollama"]
        J --> K["Validated incident<br/>severity · MITRE · action · confidence"]
    end
    subgraph L4["4 · RESPOND"]
        K --> M["Confidence gate<br/>(false-positive filter)"]
        M --> N["Escalation ladder<br/>+ allowlist"]
        N --> O[("nftables<br/>monitor / alert / rate-limit / block")]
    end
    subgraph L5["5 · LEARN"]
        K --> P[incidents.jsonl]
        O --> Q[actions.jsonl]
        P --> R["Feedback &<br/>baseline recalibration"]
        Q --> R
    end
    R -.->|retrain / recalibrate| L2
```

## How it works

1. **Sense** — Suricata watches the wire and writes flow records to `eve.json`. `live_features.py` turns
   each flow into a feature vector using one shared transform that is used for both training and serving,
   so there is no train/serve skew.
2. **Detect** — a RandomForest classifier flags known attack families; an autoencoder trained only on
   *normal* traffic flags anything that doesn't look normal (zero-day). A flow is an attack if either
   fires. SHAP explains which features triggered it, and a family classifier names the attack type.
3. **Reason** — the predicted family and SHAP evidence are sent to a local LLM (Ollama). The analyst
   retrieves the matching ATT&CK technique and runbook from a hybrid (BM25 + embeddings) knowledge base
   and returns a schema-validated incident. A hallucinated MITRE id is rejected; if the LLM is
   unavailable it falls back to a deterministic rule-based triage.
4. **Respond** — a confidence gate downgrades weak detections (the false-positive filter), repeat
   offenders climb an escalation ladder, an allowlist protects critical hosts, and the result is a
   graduated nftables action. Dry-run by default.
5. **Learn** — every incident and action is logged as JSONL for audit and feedback;
   `baseline_calibrate.py` re-fits the anomaly model on the deployment network's own normal traffic.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Ollama (on this host or another) with the models pulled:
#   ollama pull qwen3:8b && ollama pull nomic-embed-text
export OLLAMA_URL=http://127.0.0.1:11434   # or edit aegis.toml

python scripts/build_kb.py                 # seed the knowledge base
```

### Offline (a CSV of flows)

```bash
python scripts/train_export.py             # trains on data/UNSW_NB15_training-set.csv
python aegis_run.py --limit 20
```

### Live (Suricata)

```bash
python scripts/train_live.py data/NF-UNSW-NB15-V2.parquet   # live detector
sudo suricata -i eth0                                        # produce eve.json
python scripts/baseline_calibrate.py /var/log/suricata/eve.json   # learn local normal
python aegis_sensor.py --eve /var/log/suricata/eve.json
```

No Suricata? Replay labeled data as `eve.json`:

```bash
python scripts/netflow_to_eve.py data/NF-UNSW-NB15-V2.parquet 60
python aegis_sensor.py --replay data/eve_from_netflow.json
```

## Results

| Experiment | Metric | Result |
|---|---|---|
| UNSW-NB15, known attacks | classifier F1 | 0.98 |
| UNSW-NB15, autoencoder | recall | 0.71 |
| Cross-network (train UNSW → test ToN-IoT) | classifier ROC-AUC | 0.30 |
| Cross-network (train UNSW → test ToN-IoT) | **autoencoder ROC-AUC** | **0.85** |
| Live triage (LLM analyst) | false positives filtered | yes, 0 real attacks suppressed in sample |

The cross-network result is the headline: a supervised classifier does **not** transfer between networks
(ROC-AUC ≈ random), while an autoencoder trained on normal **does** (0.85). This is why Aegis builds
detection around modelling the local normal, and why `baseline_calibrate.py` exists.

## Attacks detected

Known families (from UNSW-NB15): reconnaissance, DoS, exploits, fuzzers, backdoors, generic, shellcode,
worms, analysis — each mapped to a MITRE ATT&CK technique. Unknown attacks are caught by the autoencoder
as deviations from normal. Aegis is a **flow-level** detector (volumes, rates, ports, durations, flags),
so it complements, rather than replaces, Suricata's payload/signature inspection.

## Configuration

All tunables live in `aegis.toml` — Ollama URL and model, response thresholds, the dedup window, and the
allowlist of hosts that must never be blocked. CLI flags and the `OLLAMA_URL` / `ANALYST_MODEL`
environment variables override it.

## Testing

```bash
pytest -q
```

Covers the incident schema (rejects hallucinated techniques), the response gate and escalation ladder,
the allowlist, the fallback, the knowledge-base lookup, and train/serve feature parity.

## Tech stack

Python · scikit-learn (RandomForest, MLPRegressor autoencoder) · SHAP · Ollama (local LLM) ·
rank-bm25 + embeddings (hybrid RAG) · Suricata · nftables · pydantic · Docker.

## Limitations & future work

Flow-level detection cannot see packet payloads, so content attacks inside normal-looking flows and
zero-interaction scans against filtered hosts are out of scope (pair with Suricata signatures). Planned:
persistent escalation state (Redis), Prometheus metrics + a SOC dashboard, and model-drift monitoring.

## Note on data

The UNSW-NB15 and NetFlow-V2 datasets are not included (size and license). Download them from their
official sources and place them under `data/`.
