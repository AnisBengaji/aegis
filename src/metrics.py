"""Prometheus metrics for the Aegis sensor.

If prometheus_client is installed, start() exposes /metrics on a port for
Prometheus to scrape. If it isn't, every metric becomes a no-op so the sensor
runs unchanged.
"""
from __future__ import annotations

try:
    from prometheus_client import Counter, Histogram, Gauge, start_http_server
    _ON = True
except ImportError:
    _ON = False


class _Noop:
    def inc(self, *a, **k): pass
    def observe(self, *a, **k): pass
    def set(self, *a, **k): pass
    def labels(self, *a, **k): return self


if _ON:
    FLOWS = Counter("aegis_flows_total", "Flows processed")
    INCIDENTS = Counter("aegis_incidents_total", "Incidents triaged")
    CACHE_HITS = Counter("aegis_cache_hits_total", "Verdicts served from cache")
    DROPPED = Counter("aegis_dropped_total", "Flagged flows dropped under overload")
    FALLBACK = Counter("aegis_fallback_total", "LLM fallback verdicts")
    ACTIONS = Counter("aegis_actions_total", "Response actions", ["tier"])
    FAMILY = Counter("aegis_family_total", "Detections by predicted family", ["family"])
    TRIAGE = Histogram("aegis_triage_seconds", "LLM triage latency (s)",
                       buckets=(0.5, 1, 2, 3, 5, 8, 13, 21))
    QUEUE = Gauge("aegis_queue_depth", "Current triage queue depth")
else:
    FLOWS = INCIDENTS = CACHE_HITS = DROPPED = FALLBACK = _Noop()
    ACTIONS = FAMILY = _Noop()
    TRIAGE = QUEUE = _Noop()


def start(port):
    """Start the /metrics HTTP server; return True if metrics are available."""
    if _ON:
        start_http_server(int(port))
        return True
    return False

