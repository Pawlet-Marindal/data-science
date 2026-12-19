"""Vercel serverless function: GET/POST /api/predict

Query params (GET):
  - month (YYYY-MM) : bulan yang ingin diprediksi, default bulan ini
  - model           : pola_hari | rata7 | minggu_lalu (default pola_hari)
  - produk          : nama produk tertentu (opsional)

POST body JSON:
  - { month, model, produk, data: [...] }

Header:
  - X-DS-Key : kunci rahasia yang sama di backend .env dan Vercel Env Vars

Response JSON envelope: { success, data, error? }
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ds_core import load_data, predict_7days, predict_product  # noqa: E402

EXPECTED_KEY = os.getenv("DS_API_KEY", "")
USE_MYSQL = os.getenv("USE_MYSQL", "false").lower() == "true"


class Handler(BaseHTTPRequestHandler):
    def _send(self, code: int, body: dict):
        payload = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def _auth(self) -> bool:
        key = self.headers.get("X-DS-Key") or ""
        auth = self.headers.get("Authorization", "")
        if auth.startswith("Bearer "):
            key = auth[7:]
        return bool(EXPECTED_KEY) and key == EXPECTED_KEY

    def _params(self):
        path = self.path
        if "?" in path:
            _, qs = path.split("?", 1)
        else:
            qs = ""
        params = {}
        for part in qs.split("&"):
            if "=" in part:
                k, v = part.split("=", 1)
                params[k] = v
        return params

    def _run(self, params, data_override=None):
        month = params.get("month")
        model = params.get("model", "pola_hari")
        produk = params.get("produk")

        if data_override is not None:
            import pandas as pd

            data = pd.DataFrame(data_override)
            if not data.empty and "tanggal" in data.columns:
                data["tanggal"] = pd.to_datetime(data["tanggal"])
        else:
            data = load_data(month=month, use_mysql=USE_MYSQL)

        if data.empty:
            return {
                "model": model,
                "prediksi": [],
                "message": "Data kosong untuk periode ini.",
            }

        if produk:
            return predict_product(data, produk, model_name=model)
        return predict_7days(data, model_name=model)

    def do_GET(self):
        if not self._auth():
            self._send(401, {"success": False, "error": "unauthorized"})
            return

        try:
            params = self._params()
            hasil = self._run(params)
            self._send(200, {"success": True, "data": hasil})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"success": False, "error": str(exc)})

    def do_POST(self):
        if not self._auth():
            self._send(401, {"success": False, "error": "unauthorized"})
            return

        try:
            length = int(self.headers.get("Content-Length", 0))
            raw = self.rfile.read(length) if length else b"{}"
            body = json.loads(raw.decode("utf-8")) if raw else {}

            params = {
                "month": body.get("month"),
                "model": body.get("model", "pola_hari"),
                "produk": body.get("produk"),
            }
            data_override = body.get("data")

            hasil = self._run(params, data_override=data_override)
            self._send(200, {"success": True, "data": hasil})
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"success": False, "error": str(exc)})
