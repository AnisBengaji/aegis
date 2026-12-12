"""Persistent escalation state (SQLite).

Keeps per-source offence counts across restarts so the alert->block ladder is
not lost when the sensor stops. Offences older than `window` seconds decay, so
a single stale alert can't keep a host on the ladder forever.
"""
from __future__ import annotations
import sqlite3
import time
import threading


class StateStore:
    def __init__(self, path):
        self.cx = sqlite3.connect(str(path), check_same_thread=False)
        self.cx.execute("CREATE TABLE IF NOT EXISTS offences("
                        "source TEXT PRIMARY KEY, count INTEGER, last REAL)")
        self.cx.commit()
        self._lock = threading.Lock()

    def bump(self, source, window):
        """Increment (or restart, if the last offence is older than window) and return the count."""
        now = time.time()
        with self._lock:
            row = self.cx.execute("SELECT count, last FROM offences WHERE source=?",
                                   (source,)).fetchone()
            count = row[0] + 1 if (row and now - row[1] < window) else 1
            self.cx.execute(
                "INSERT INTO offences(source, count, last) VALUES(?,?,?) "
                "ON CONFLICT(source) DO UPDATE SET count=excluded.count, last=excluded.last",
                (source, count, now))
            self.cx.commit()
            return count

    def active(self, window):
        """Sources still within the offence window, highest count first."""
        now = time.time()
        with self._lock:
            rows = self.cx.execute("SELECT source, count, last FROM offences").fetchall()
        return sorted([(s, c, l) for s, c, l in rows if now - l < window],
                      key=lambda r: -r[1])

    def clear(self, source=None):
        with self._lock:
            if source:
                self.cx.execute("DELETE FROM offences WHERE source=?", (source,))
            else:
                self.cx.execute("DELETE FROM offences")
            self.cx.commit()
