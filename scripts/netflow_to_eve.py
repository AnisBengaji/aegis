"""Turn NetFlow-V2 rows into Suricata-format eve.json flow events, so the live
sensor can be demonstrated on real labeled data without installing Suricata.

    python scripts/netflow_to_eve.py data/NF-UNSW-NB15-V2.parquet [N] [out.json]

Then:  python aegis_sensor.py --replay data/eve_from_netflow.json
Each event carries the true label in `aegis_truth` (the sensor ignores it; it's
there so you can eyeball detector accuracy).
"""
import sys
import json
import pathlib
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
NUM_TO_NAME = {6: "TCP", 17: "UDP", 1: "ICMP"}


def load_any(path):
    return pd.read_parquet(path) if str(path).endswith(".parquet") else pd.read_csv(path)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: python scripts/netflow_to_eve.py <netflow> [N] [out]")
    path = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 80
    out = sys.argv[3] if len(sys.argv) > 3 else str(ROOT / "data/eve_from_netflow.json")

    raw = load_any(path)
    raw.columns = [c.strip().lower() for c in raw.columns]

    # balanced-ish sample: half attacks, half benign, so the demo shows both
    atk = raw[raw["label"] == 1]
    ben = raw[raw["label"] == 0]
    take = n // 2
    sample = pd.concat([atk.sample(min(take, len(atk)), random_state=1),
                        ben.sample(min(n - take, len(ben)), random_state=1)]
                       ).sample(frac=1, random_state=2)   # shuffle

    def g(row, k, d=0):
        return row[k] if k in row and pd.notna(row[k]) else d

    def ip(row, key, idx, label):
        """Use the dataset IP; if it's anonymised (0.0.0.0/blank), synthesise a
        realistic one so dedup, escalation and blocking are demonstrable."""
        v = str(g(row, key, "")).strip()
        if v and v not in ("0.0.0.0", "nan"):
            return v
        if key == "ipv4_dst_addr":
            return "192.168.1.5"                      # a single internal target
        # distinct attackers (TEST-NET-3) vs internal benign hosts
        return f"203.0.113.{idx % 12}" if label == 1 else f"192.168.1.{10 + idx % 30}"

    with open(out, "w") as f:
        for idx, row in enumerate(sample.to_dict("records")):
            proto = NUM_TO_NAME.get(int(g(row, "protocol", 6)), "TCP")
            lbl = int(g(row, "label"))
            ev = {"event_type": "flow",
                  "src_ip": ip(row, "ipv4_src_addr", idx, lbl),
                  "dest_ip": ip(row, "ipv4_dst_addr", idx, lbl),
                  "dest_port": int(g(row, "l4_dst_port", 0)),
                  "proto": proto,
                  "flow": {"bytes_toserver": int(g(row, "in_bytes")),
                           "bytes_toclient": int(g(row, "out_bytes")),
                           "pkts_toserver": int(g(row, "in_pkts")),
                           "pkts_toclient": int(g(row, "out_pkts")),
                           "age": float(g(row, "flow_duration_milliseconds")) / 1000.0},
                  "aegis_truth": {"label": int(g(row, "label")),
                                  "attack": str(g(row, "attack", "Benign"))}}
            if proto == "TCP":
                tcp = {"tcp_flags": format(int(g(row, "tcp_flags")), "x")}
                if "client_tcp_flags" in row:
                    tcp["tcp_flags_ts"] = format(int(g(row, "client_tcp_flags")), "x")
                if "server_tcp_flags" in row:
                    tcp["tcp_flags_tc"] = format(int(g(row, "server_tcp_flags")), "x")
                ev["tcp"] = tcp
            f.write(json.dumps(ev) + "\n")

    print(f"wrote {len(sample)} eve flow events to {out}")


if __name__ == "__main__":
    main()
