"""Vercel serverless function: GET /api/health"""
import json
import os
from http.server import BaseHTTPRequestHandler


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_GET(self):
        self._send(200, {
            "success": True,
            "service": "pawlet-ds-api",
            "status": "ok",
            "configured": bool(os.getenv("DS_API_KEY")),
        })
