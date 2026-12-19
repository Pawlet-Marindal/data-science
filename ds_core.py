"""Logika prediksi murni untuk Pawlet DS API.

Tidak ada impor Streamlit di sini. Digunakan oleh:
- api/predict.py  (Vercel serverless function)
- latih_ulang.py  (opsional, di masa depan)

Sumber data bisa berupa CSV (development) atau MySQL (produksi melalui BE).
"""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent

# Reuse prediksi.py yang ada (tidak ada impor Streamlit di dalamnya).
sys.path.insert(0, str(BASE))
import prediksi as P  # noqa: E402


# ---------------------------------------------------------------------------
# Loader data
# ---------------------------------------------------------------------------
def load_from_csv(path: str | None = None) -> pd.DataFrame:
    """Muat data_bersih.csv, atau bangun dari 3 kalau tidak ada."""
    if path is None:
        path = BASE / "data_bersih.csv"
    if not Path(path).exists():
        produk = pd.read_csv(BASE / "products.csv")
        transaksi = pd.read_csv(BASE / "transactions.csv")
        item = pd.read_csv(BASE / "transaction_items.csv")
        data = (
            item.merge(transaksi[["id", "tanggal"]], left_on="transactionId", right_on="id")
            .merge(produk[["id", "nama", "kategori"]], left_on="productId", right_on="id")
        )
        data["modal"] = data.qty * data.hargaModal
        data["penjualan"] = data.qty * data.hargaJual
        data["keuntungan"] = data.penjualan - data.modal
        data["tanggal"] = pd.to_datetime(data["tanggal"])
        return data[
            ["transactionId", "tanggal", "nama", "kategori", "qty", "modal", "penjualan", "keuntungan"]
        ]
    return pd.read_csv(path, parse_dates=["tanggal"])


def load_from_mysql(
    host: str,
    user: str,
    password: str,
    database: str,
    port: int = 3306,
    month: str | None = None,
    ssl: dict | None = None,
) -> pd.DataFrame:
    """Muat transaksi aktif dari MySQL Pawlet untuk bulan tertentu."""
    import pymysql

    conn = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        cursorclass=pymysql.cursors.DictCursor,
        connect_timeout=10,
        ssl=ssl,
    )
    try:
        query = """
            SELECT
                ti.transactionId,
                t.created_at AS tanggal,
                ti.product_name_snapshot AS nama,
                p.kategori,
                ti.quantity AS qty,
                ti.subtotal_cost AS modal,
                ti.subtotal_sales AS penjualan,
                (ti.subtotal_sales - ti.subtotal_cost) AS keuntungan
            FROM transaction_items ti
            JOIN transactions t ON t.id = ti.transaction_id
            LEFT JOIN products p ON p.id = ti.product_id
            WHERE t.status = 'active'
        """
        params: list = []
        if month:
            query += " AND t.created_at >= %s AND t.created_at < DATE_ADD(%s, INTERVAL 1 MONTH)"
            params.extend([f"{month}-01", f"{month}-01"])
        df = pd.read_sql(query, conn, params=params)
    finally:
        conn.close()

    if not df.empty:
        df["tanggal"] = pd.to_datetime(df["tanggal"])
    return df


def load_data(month: str | None = None, use_mysql: bool = False) -> pd.DataFrame:
    """Pilih sumber data menurut env."""
    if use_mysql:
        return load_from_mysql(
            host=os.getenv("DB_HOST", "127.0.0.1"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASSWORD", ""),
            database=os.getenv("DB_NAME", "pawlet_db"),
            port=int(os.getenv("DB_PORT", "3306")),
            month=month,
        )
    return load_from_csv()


# ---------------------------------------------------------------------------
# Prediksi
# ---------------------------------------------------------------------------
def build_series(data: pd.DataFrame) -> pd.DataFrame:
    """Deret jumlah terjual per produk per hari (dari prediksi.py)."""
    return P.buat_deret(data)


def predict_7days(data: pd.DataFrame, model_name: str = "pola_hari") -> dict:
    """Prediksi 7 hari ke depan untuk semua produk."""
    q = build_series(data)
    if model_name not in P.MODEL:
        raise ValueError(f"Model '{model_name}' tidak tersedia. Pilih: {list(P.MODEL.keys())}")
    pred = P.MODEL[model_name](q)
    result = []
    for tgl in pred.index:
        for produk in pred.columns:
            result.append({
                "tanggal": str(tgl.date()),
                "produk": produk,
                "prediksi_qty": round(float(pred.loc[tgl, produk]), 2),
            })
    total = float(pred.sum().sum())
    return {
        "model": model_name,
        "data_sampai": str(q.index[-1].date()),
        "total_prediksi_7hari": round(total, 2),
        "prediksi": result,
    }


def predict_product(data: pd.DataFrame, produk: str, model_name: str = "pola_hari") -> dict:
    """Prediksi 7 hari untuk satu produk."""
    q = build_series(data)
    if produk not in q.columns:
        raise ValueError(f"Produk '{produk}' tidak ditemukan dalam data.")
    pred = P.MODEL[model_name](q)[[produk]]
    result = []
    for tgl in pred.index:
        result.append({
            "tanggal": str(tgl.date()),
            "prediksi_qty": round(float(pred.loc[tgl, produk]), 2),
        })
    total = float(pred.sum().iloc[0])
    return {
        "produk": produk,
        "model": model_name,
        "data_sampai": str(q.index[-1].date()),
        "total_prediksi_7hari": round(total, 2),
        "prediksi": result,
    }


def stok_minimum(data: pd.DataFrame, stok_sekarang: dict[str, int] | None = None, tunggu: int = 3, z: float = 1.65) -> list[dict]:
    """Hitung stok minimum per produk (mirip tab Stok di app.py)."""
    q = build_series(data)
    out = []
    for produk in q.columns:
        seri = q[produk]
        rata = float(seri.mean())
        sd = float(seri.std()) if len(seri) > 1 else 0.0
        minimum = int(np.ceil(rata * tunggu + z * sd * np.sqrt(tunggu)))
        stok = stok_sekarang.get(produk) if stok_sekarang else None
        status = "aman"
        if stok is not None:
            status = "perlu_pesan" if stok <= minimum else "aman"
        out.append({
            "produk": produk,
            "terjual_per_hari": round(rata, 2),
            "simpangan": round(sd, 2),
            "stok_minimum": minimum,
            "stok_sekarang": stok,
            "status": status,
        })
    out.sort(key=lambda x: x["stok_minimum"], reverse=True)
    return out
