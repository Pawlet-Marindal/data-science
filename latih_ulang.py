"""Latih ulang model prediksi penjualan Pawlet. Jalankan berkala, misalnya seminggu sekali.

Contoh:
    python latih_ulang.py                      # pakai data_bersih.csv di folder ini
    python latih_ulang.py --data ekspor.csv    # pakai file lain berformat data_bersih
    python latih_ulang.py --simulasi           # bangun ulang riwayat dengan mensimulasikan data yang bertambah

Setiap kali dijalankan:
1. Keempat model diuji pada 7 hari terakhir yang sudah diketahui (validasi). Model dengan galat
   mingguan terkecil dipilih.
2. Semua model dilatih ulang dengan seluruh data, lalu memprediksi 7 hari ke depan.
3. Prediksi dari run sebelumnya dicocokkan dengan penjualan yang sekarang sudah terjadi. Hasilnya
   (akurasi terealisasi) menunjukkan apakah prediksi makin akurat seiring data bertambah.

Hasil ditulis ke folder prediksi/ dan dibaca oleh dasbor (app.py).
"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import prediksi as P

BASE = Path(__file__).parent
OUT = BASE / "prediksi"
F_RIWAYAT_LATIH = OUT / "riwayat_latih.csv"
F_RIWAYAT_PRED = OUT / "riwayat_prediksi.csv"
F_TEREALISASI = OUT / "akurasi_terealisasi.csv"
F_TERBARU = OUT / "prediksi_terbaru.csv"
F_MINGGUAN = OUT / "prediksi_mingguan.csv"
F_LSTM = OUT / "model_lstm.pt"
Z80 = 1.2816   # rentang 80%


def muat_data(path: Path | None) -> pd.DataFrame:
    if path is None:
        path = BASE / "data_bersih.csv"
        if not path.exists():
            produk = pd.read_csv(BASE / "products.csv")
            trx = pd.read_csv(BASE / "transactions.csv")
            item = pd.read_csv(BASE / "transaction_items.csv")
            data = (item.merge(trx[["id", "tanggal"]], left_on="transactionId", right_on="id")
                        .merge(produk[["id", "nama", "kategori"]], left_on="productId", right_on="id"))
            return data[["tanggal", "nama", "kategori", "qty"]]
    return pd.read_csv(path)[["tanggal", "nama", "kategori", "qty"]]


def satu_run(q: pd.DataFrame, kategori: dict, jenis: str, log=print) -> None:
    data_sampai = q.index[-1].date().isoformat()
    log(f"\n== Run: data sampai {data_sampai} ({len(q)} hari, {jenis})")

    # 1. Validasi pada 7 hari terakhir
    latih, uji = q.iloc[:-P.HORIZON], q.iloc[-P.HORIZON:]
    val, pred_val = {}, {}
    for m, fungsi in P.MODEL.items():
        try:
            pred_val[m] = fungsi(latih)
        except ValueError as e:
            log(f"   {m}: dilewati ({e})")
            continue
        val[m] = P.metrik(pred_val[m], uji)
        log(f"   validasi {m:12s} WAPE mingguan {val[m]['wape_mingguan']:.3f}")
    terpilih = min(val, key=lambda m: val[m]["wape_mingguan"])
    log(f"   -> model terpilih: {terpilih}")

    # Ketidakpastian: varians = phi x rata-rata (overdispersi Poisson), phi dari galat validasi model terpilih
    p, a = pred_val[terpilih].align(uji, join="inner")
    phi = float(((a - p) ** 2).values.sum() / max(p.values.sum(), 1e-6))

    # 2. Latih ulang semua model dengan seluruh data, prediksi 7 hari ke depan
    semua = []
    for m, fungsi in P.MODEL.items():
        if m not in val:
            continue
        if m == "lstm":
            pred, paket = fungsi(q, kembalikan_model=True)
            import torch
            torch.save(paket, F_LSTM)   # disimpan agar bisa dipakai ulang tanpa melatih dari awal
        else:
            pred = fungsi(q)
        panjang = pred.stack().rename("prediksi").reset_index()
        panjang.columns = ["tanggal", "nama", "prediksi"]
        panjang.insert(0, "data_sampai", data_sampai)
        panjang["model"] = m
        semua.append(panjang)
    baru = pd.concat(semua)
    baru["tanggal"] = pd.to_datetime(baru.tanggal).dt.date.astype(str)

    lama = pd.read_csv(F_RIWAYAT_PRED) if F_RIWAYAT_PRED.exists() else pd.DataFrame()
    if not lama.empty:
        lama = lama[lama.data_sampai != data_sampai]
    pd.concat([lama, baru]).to_csv(F_RIWAYAT_PRED, index=False)

    # Prediksi terbaru (model terpilih)
    pilih = baru[baru.model == terpilih].copy()
    pilih["kategori"] = pilih.nama.map(kategori)
    pilih.to_csv(F_TERBARU, index=False)
    mingguan = pilih.groupby(["nama", "kategori"], as_index=False).prediksi.sum().rename(columns={"prediksi": "prediksi_7hari"})
    sd = np.sqrt(phi * mingguan.prediksi_7hari)
    mingguan["bawah"] = np.floor(np.clip(mingguan.prediksi_7hari - Z80 * sd, 0, None)).astype(int)
    mingguan["atas"] = np.ceil(mingguan.prediksi_7hari + Z80 * sd).astype(int)
    mingguan["prediksi_7hari"] = mingguan.prediksi_7hari.round(1)
    mingguan["model"] = terpilih
    mingguan["data_sampai"] = data_sampai
    mingguan.sort_values("prediksi_7hari", ascending=False).to_csv(F_MINGGUAN, index=False)

    # Catatan run
    baris = {"waktu_latih": datetime.now().isoformat(timespec="seconds"), "data_sampai": data_sampai,
             "jumlah_hari": len(q), "jenis": jenis, "model_terpilih": terpilih, "phi": round(phi, 3)}
    for m, v in val.items():
        baris[f"val_wape_mingguan_{m}"] = round(v["wape_mingguan"], 4)
        baris[f"val_mae_harian_{m}"] = round(v["mae_harian"], 4)
    riwayat = pd.read_csv(F_RIWAYAT_LATIH) if F_RIWAYAT_LATIH.exists() else pd.DataFrame()
    if not riwayat.empty:
        riwayat = riwayat[riwayat.data_sampai != data_sampai]
    pd.concat([riwayat, pd.DataFrame([baris])]).to_csv(F_RIWAYAT_LATIH, index=False)


def hitung_terealisasi(q: pd.DataFrame) -> pd.DataFrame:
    """Mencocokkan semua prediksi lama dengan penjualan yang sudah terjadi."""
    if not F_RIWAYAT_PRED.exists():
        return pd.DataFrame()
    rp = pd.read_csv(F_RIWAYAT_PRED)
    rl = pd.read_csv(F_RIWAYAT_LATIH).set_index("data_sampai")
    aktual = q.copy()
    aktual.index = aktual.index.date.astype(str)
    baris = []
    for (sampai, m), g in rp.groupby(["data_sampai", "model"]):
        tgl = sorted(g.tanggal.unique())
        if not set(tgl) <= set(aktual.index):
            continue                     # minggu ini belum lewat, belum bisa dinilai
        pred = g.pivot(index="tanggal", columns="nama", values="prediksi")
        akt = aktual.loc[tgl, pred.columns]
        baris.append({"data_sampai": sampai, "jumlah_hari": int(rl.loc[sampai, "jumlah_hari"]),
                      "jenis": rl.loc[sampai, "jenis"], "model": m,
                      "dipakai": m == rl.loc[sampai, "model_terpilih"], **P.metrik(pred, akt)})
    hasil = pd.DataFrame(baris).sort_values(["data_sampai", "model"])
    hasil.to_csv(F_TEREALISASI, index=False)
    return hasil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, help="CSV berformat data_bersih (kolom tanggal, nama, kategori, qty)")
    ap.add_argument("--simulasi", action="store_true",
                    help="hapus riwayat lalu latih tiap 7 hari mulai hari ke-35 untuk mensimulasikan data yang bertambah")
    args = ap.parse_args()

    OUT.mkdir(exist_ok=True)
    data = muat_data(args.data)
    kategori = data.drop_duplicates("nama").set_index("nama").kategori.to_dict()
    q = P.buat_deret(data)

    if args.simulasi:
        for f in [F_RIWAYAT_LATIH, F_RIWAYAT_PRED, F_TEREALISASI]:
            f.unlink(missing_ok=True)
        potong = list(range(35, len(q), 7))
        if potong[-1] != len(q):
            potong.append(len(q))
        for n in potong:
            satu_run(q.iloc[:n], kategori, "simulasi")
    else:
        satu_run(q, kategori, "nyata")

    hasil = hitung_terealisasi(q)
    if not hasil.empty:
        print("\nAkurasi terealisasi (WAPE mingguan, makin kecil makin baik):")
        print(hasil.pivot(index="jumlah_hari", columns="model", values="wape_mingguan").round(3).to_string())
    print(f"\nSelesai. Hasil di {OUT}")


if __name__ == "__main__":
    main()
