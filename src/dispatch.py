"""Send incidents out to a SOAR webhook (n8n / Shuffle).

Fire-and-forget: if no webhook is configured, or the POST fails, the sensor
keeps running — the local response still happened; the workflow is extra.
"""
from __future__ import annotations
import requests


class Dispatcher:
    def __init__(self, url=None, token=None, timeout=5):
        self.url = url or None
        self.token = token
        self.timeout = timeout

    def send(self, record):
        if not self.url:
            return False
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["X-Aegis-Token"] = self.token
        try:
            requests.post(self.url, json=record, headers=headers, timeout=self.timeout)
            return True
        except Exception:
            return False

