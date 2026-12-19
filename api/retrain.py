"""Vercel serverless function: POST /api/retrain

Menjalankan latih ulang model dan mengembalikan ringkasan.
Hasilnya dikembalikan sebagai respons (tidak disimpan ke file lokal karena
Vercel serverless bersifat stateless). Untuk produksi, simpan hasil ke MySQL
atau Vercel KV/Blob melalui env DATABASE_URL.
"""
import json
import os
import sys
from http.server import BaseHTTPRequestHandler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ds_core import load_data  # noqa: E402
import prediksi as P  # noqa: E402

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

    def do_POST(self):
        if not self._auth():
            self._send(401, {"success": False, "error": "unauthorized"})
            return

        try:
            data = load_data(use_mysql=USE_MYSQL)
            if data.empty:
                self._send(200, {"success": True, "data": {"message": "Data kosong, retrain dilewati."}})
                return

            q = P.buat_deret(data)

            # Validasi 7 hari terakhir untuk memilih model terbaik (mirip latih_ulang.py)
            latih, uji = q.iloc[:-P.HORIZON], q.iloc[-P.HORIZON:]
            val = {}
            for m, fungsi in P.MODEL.items():
                try:
                    pred_val = fungsi(latih)
                    val[m] = P.metrik(pred_val, uji)
                except ValueError:
                    continue

            if not val:
                self._send(400, {"success": False, "error": "Tidak ada model yang valid untuk data ini."})
                return

            terpilih = min(val, key=lambda m: val[m]["wape_mingguan"])

            # Prediksi 7 hari ke depan dengan seluruh data
            pred = P.MODEL[terpilih](q)
            hasil = []
            for tgl in pred.index:
                for produk in pred.columns:
                    hasil.append({
                        "tanggal": str(tgl.date()),
                        "produk": produk,
                        "prediksi_qty": round(float(pred.loc[tgl, produk]), 2),
                    })

            self._send(200, {
                "success": True,
                "data": {
                    "model_terpilih": terpilih,
                    "validasi": {m: round(v["wape_mingguan"], 4) for m, v in val.items()},
                    "data_sampai": str(q.index[-1].date()),
                    "total_prediksi_7hari": round(float(pred.sum().sum()), 2),
                    "prediksi": hasil,
                },
            })
        except Exception as exc:  # noqa: BLE001
            self._send(500, {"success": False, "error": str(exc)})
