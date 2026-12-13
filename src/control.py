"""Tiny HTTP control endpoint so the SOAR workflow can act back on Aegis.

POST /block   {"source": "1.2.3.4", "ttl": 3600}
POST /unblock {"source": "1.2.3.4"}

Guarded by a shared token (X-Aegis-Token). This is how a human's "Block" click
in Slack/Discord, routed through n8n, reaches the firewall — the decision is
made in the workflow, the enforcement happens here.
"""
from __future__ import annotations
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def make_server(port, token, on_block, on_unblock):
    class Handler(BaseHTTPRequestHandler):
        def _authed(self):
            return (not token) or self.headers.get("X-Aegis-Token") == token

        def _body(self):
            n = int(self.headers.get("Content-Length", 0) or 0)
            try:
                return json.loads(self.rfile.read(n) or b"{}")
            except ValueError:
                return {}

        def _reply(self, code, obj):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(obj).encode())

        def do_POST(self):
            if not self._authed():
                return self._reply(401, {"error": "unauthorized"})
            body = self._body()
            src = body.get("source")
            path = self.path.rstrip("/")
            if path == "/block" and src:
                ok = on_block(src, body.get("ttl"))
                return self._reply(200 if ok else 500, {"blocked": src, "ok": ok})
            if path == "/unblock" and src:
                ok = on_unblock(src)
                return self._reply(200 if ok else 500, {"unblocked": src, "ok": ok})
            return self._reply(400, {"error": "bad request"})

        def log_message(self, *a):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", int(port)), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv

