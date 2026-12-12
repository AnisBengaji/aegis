"""Shared feature transform for the live sensor path.

The SAME `vectorize()` is used to train the model (over NetFlow records) and to
score live Suricata flows, so there is no training/serving skew. Everything the
model sees can be computed from a Suricata eve.json flow event, so the model
trained here actually works on live traffic.

Raw "core" fields (what both sources provide):
    proto, dst_port, duration_ms, in_bytes, out_bytes, in_pkts, out_pkts, tcp_flags
"""
from __future__ import annotations

PROTO_NUM = {6: "tcp", 17: "udp", 1: "icmp"}


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def features_from_netflow(row):
    """Core fields from one NetFlow-V2 record (keys already lower-cased)."""
    proto = PROTO_NUM.get(int(_num(row.get("protocol"))), "other")
    return {"proto": proto,
            "dst_port": _num(row.get("l4_dst_port")),
            "duration_ms": _num(row.get("flow_duration_milliseconds")),
            "in_bytes": _num(row.get("in_bytes")),
            "out_bytes": _num(row.get("out_bytes")),
            "in_pkts": _num(row.get("in_pkts")),
            "out_pkts": _num(row.get("out_pkts")),
            "tcp_flags": _num(row.get("tcp_flags"))}


def features_from_suricata(ev):
    """(core, meta) from one Suricata eve.json flow event.

    meta carries src/dest for the responder and dedup; it is NOT a model input.
    """
    f = ev.get("flow", {}) or {}
    proto = str(ev.get("proto", "")).lower()
    proto = proto if proto in ("tcp", "udp", "icmp") else "other"

    age = f.get("age")
    duration_ms = _num(age) * 1000.0 if age is not None else 0.0

    tcp_flags = 0.0
    hexflags = (ev.get("tcp", {}) or {}).get("tcp_flags")
    if hexflags:
        try:
            tcp_flags = float(int(str(hexflags), 16))
        except ValueError:
            tcp_flags = 0.0

    core = {"proto": proto,
            "dst_port": _num(ev.get("dest_port")),
            "duration_ms": duration_ms,
            "in_bytes": _num(f.get("bytes_toserver")),
            "out_bytes": _num(f.get("bytes_toclient")),
            "in_pkts": _num(f.get("pkts_toserver")),
            "out_pkts": _num(f.get("pkts_toclient")),
            "tcp_flags": tcp_flags}
    meta = {"src_ip": ev.get("src_ip"), "dest_ip": ev.get("dest_ip"),
            "dest_port": ev.get("dest_port"), "proto": proto}
    return core, meta


def vectorize(core):
    """Core fields -> the fixed numeric feature dict the model is trained on.

    This is the single source of truth for feature engineering; keys and their
    order never change, so training and serving stay aligned.
    """
    ib, ob = core["in_bytes"], core["out_bytes"]
    ip, op = core["in_pkts"], core["out_pkts"]
    tb, tp = ib + ob, ip + op
    dur = max(core["duration_ms"], 1.0)
    proto = core["proto"]
    return {
        "dst_port": core["dst_port"],
        "duration_ms": core["duration_ms"],
        "in_bytes": ib, "out_bytes": ob, "in_pkts": ip, "out_pkts": op,
        "total_bytes": tb, "total_pkts": tp,
        "bytes_per_pkt": tb / max(tp, 1.0),
        "in_out_byte_ratio": ib / (ob + 1.0),
        "bytes_per_ms": tb / dur,
        "pkts_per_ms": tp / dur,
        "tcp_flags": core["tcp_flags"],
        "proto_tcp": 1.0 if proto == "tcp" else 0.0,
        "proto_udp": 1.0 if proto == "udp" else 0.0,
        "proto_icmp": 1.0 if proto == "icmp" else 0.0,
        "proto_other": 1.0 if proto not in ("tcp", "udp", "icmp") else 0.0,
    }


# fixed column order, derived once from a zero sample
LIVE_FEATURES = list(vectorize(features_from_netflow({})).keys())
