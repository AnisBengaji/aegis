"""Shared feature transform for the live sensor path.

The SAME `vectorize()` is used to train the model (over NetFlow records) and to
score live Suricata flows, so there is no training/serving skew. Everything the
model sees can be computed from a Suricata eve.json flow event.

Raw "core" fields (both sources provide these):
    proto, dst_port, duration_ms, in_bytes, out_bytes, in_pkts, out_pkts,
    tcp_flags (aggregate), client_flags (to-server), server_flags (to-client)

The vector adds directional symmetry, per-direction packet size / throughput,
and a decomposition of the TCP flags into individual bits — which is what lets
the model tell a one-way SYN scan apart from a normal two-way handshake.
"""
from __future__ import annotations

PROTO_NUM = {6: "tcp", 17: "udp", 1: "icmp"}


def _num(x, default=0.0):
    try:
        return float(x)
    except (TypeError, ValueError):
        return default


def _flag_bits(v):
    v = int(v)
    return {"fin": 1.0 if v & 0x01 else 0.0,
            "syn": 1.0 if v & 0x02 else 0.0,
            "rst": 1.0 if v & 0x04 else 0.0,
            "psh": 1.0 if v & 0x08 else 0.0,
            "ack": 1.0 if v & 0x10 else 0.0,
            "urg": 1.0 if v & 0x20 else 0.0}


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
            "tcp_flags": _num(row.get("tcp_flags")),
            "client_flags": _num(row.get("client_tcp_flags")),
            "server_flags": _num(row.get("server_tcp_flags"))}


def features_from_suricata(ev):
    """(core, meta) from one Suricata eve.json flow event."""
    f = ev.get("flow", {}) or {}
    tcp = ev.get("tcp", {}) or {}
    proto = str(ev.get("proto", "")).lower()
    proto = proto if proto in ("tcp", "udp", "icmp") else "other"

    age = f.get("age")
    duration_ms = _num(age) * 1000.0 if age is not None else 0.0

    def hx(key):
        h = tcp.get(key)
        if not h:
            return 0.0
        try:
            return float(int(str(h), 16))
        except ValueError:
            return 0.0

    core = {"proto": proto,
            "dst_port": _num(ev.get("dest_port")),
            "duration_ms": duration_ms,
            "in_bytes": _num(f.get("bytes_toserver")),
            "out_bytes": _num(f.get("bytes_toclient")),
            "in_pkts": _num(f.get("pkts_toserver")),
            "out_pkts": _num(f.get("pkts_toclient")),
            "tcp_flags": hx("tcp_flags"),
            "client_flags": hx("tcp_flags_ts"),   # to-server = client
            "server_flags": hx("tcp_flags_tc")}   # to-client = server
    meta = {"src_ip": ev.get("src_ip"), "dest_ip": ev.get("dest_ip"),
            "dest_port": ev.get("dest_port"), "proto": proto}
    return core, meta


def vectorize(core):
    """Core fields -> the fixed numeric feature vector the model is trained on."""
    ib, ob = core["in_bytes"], core["out_bytes"]
    ip, op = core["in_pkts"], core["out_pkts"]
    tb, tp = ib + ob, ip + op
    dur = max(core["duration_ms"], 1.0)
    proto = core["proto"]
    agg = _flag_bits(core.get("tcp_flags", 0))
    cli = _flag_bits(core.get("client_flags", 0))
    srv = _flag_bits(core.get("server_flags", 0))
    return {
        "dst_port": core["dst_port"],
        "duration_ms": core["duration_ms"],
        "in_bytes": ib, "out_bytes": ob, "in_pkts": ip, "out_pkts": op,
        "total_bytes": tb, "total_pkts": tp,
        "bytes_per_pkt": tb / max(tp, 1.0),
        "in_avg_pkt": ib / max(ip, 1.0),
        "out_avg_pkt": ob / max(op, 1.0),
        "in_out_byte_ratio": ib / (ob + 1.0),
        "byte_symmetry": (ib - ob) / (tb + 1.0),     # +1 one-way, 0 balanced, -1 reverse
        "pkt_symmetry": (ip - op) / (tp + 1.0),
        "bytes_per_ms": tb / dur,
        "pkts_per_ms": tp / dur,
        "in_bytes_per_ms": ib / dur,
        "out_bytes_per_ms": ob / dur,
        "f_fin": agg["fin"], "f_syn": agg["syn"], "f_rst": agg["rst"],
        "f_psh": agg["psh"], "f_ack": agg["ack"], "f_urg": agg["urg"],
        "c_syn": cli["syn"], "c_ack": cli["ack"],     # client handshake
        "s_syn": srv["syn"], "s_ack": srv["ack"],     # server response
        "proto_tcp": 1.0 if proto == "tcp" else 0.0,
        "proto_udp": 1.0 if proto == "udp" else 0.0,
        "proto_icmp": 1.0 if proto == "icmp" else 0.0,
        "proto_other": 1.0 if proto not in ("tcp", "udp", "icmp") else 0.0,
    }


# fixed column order, derived once from a zero sample
LIVE_FEATURES = list(vectorize(features_from_netflow({})).keys())
