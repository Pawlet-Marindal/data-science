"""Prediksi jumlah terjual per produk untuk 7 hari ke depan (Pawlet / Marindal Petshop).

Dipakai oleh:
- Pawlet_Prediksi_Penjualan.ipynb  (eksperimen dan penjelasan)
- latih_ulang.py                   (dijalankan berkala saat data baru masuk)
- app.py                           (dasbor hanya membaca file hasil di folder prediksi/)

Empat model dibandingkan dengan cara yang sama:
1. rata7     : rata-rata 7 hari terakhir per produk
2. minggu_lalu: sama dengan hari yang sama minggu lalu
3. pola_hari : rata-rata produk x faktor hari dalam seminggu
4. lstm      : satu LSTM global untuk semua produk (PyTorch)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HORIZON = 7          # hari yang diprediksi
LOOKBACK = 14        # panjang riwayat yang dilihat LSTM
NAMA_MODEL = {
    "rata7": "Rata-rata 7 hari",
    "minggu_lalu": "Sama dengan minggu lalu",
    "pola_hari": "Rata-rata x pola hari",
    "lstm": "LSTM",
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def buat_deret(data: pd.DataFrame) -> pd.DataFrame:
    """Tabel jumlah terjual: baris = tanggal (lengkap, hari tanpa penjualan = 0), kolom = produk."""
    data = data.copy()
    data["tanggal"] = pd.to_datetime(data["tanggal"]).dt.normalize()
    hari = pd.date_range(data.tanggal.min(), data.tanggal.max(), freq="D")
    q = data.pivot_table(index="tanggal", columns="nama", values="qty", aggfunc="sum")
    return q.reindex(hari).fillna(0.0)


def tanggal_depan(q: pd.DataFrame, h: int = HORIZON) -> pd.DatetimeIndex:
    return pd.date_range(q.index[-1] + pd.Timedelta(days=1), periods=h, freq="D")


# ---------------------------------------------------------------------------
# Model sederhana (baseline)
# ---------------------------------------------------------------------------
def model_rata7(q: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    rata = q.tail(7).mean()
    return pd.DataFrame([rata.values] * h, index=tanggal_depan(q, h), columns=q.columns)


def model_minggu_lalu(q: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    idx = tanggal_depan(q, h)
    baris = [q.loc[t - pd.Timedelta(days=7)].values for t in idx]
    return pd.DataFrame(baris, index=idx, columns=q.columns)


def model_pola_hari(q: pd.DataFrame, h: int = HORIZON) -> pd.DataFrame:
    """Rata-rata harian tiap produk dikali faktor hari (dihitung dari total semua produk agar stabil)."""
    total = q.sum(axis=1)
    faktor = total.groupby(total.index.day_of_week).mean() / total.mean()
    rata = q.mean()
    idx = tanggal_depan(q, h)
    baris = [rata.values * faktor.get(t.day_of_week, 1.0) for t in idx]
    return pd.DataFrame(baris, index=idx, columns=q.columns)


# ---------------------------------------------------------------------------
# LSTM global
# ---------------------------------------------------------------------------
def _fitur_hari(tanggal: pd.DatetimeIndex) -> np.ndarray:
    """One-hot hari dalam seminggu (7 kolom)."""
    return np.eye(7, dtype=np.float32)[tanggal.day_of_week]


def _jendela(q: pd.DataFrame, skala: np.ndarray):
    """Membuat pasangan (riwayat LOOKBACK hari, HORIZON hari berikutnya) untuk semua produk."""
    nilai = (q.values / skala).astype(np.float32)          # hari x produk
    hari = _fitur_hari(q.index)                             # hari x 7
    X, H, Y = [], [], []
    for awal in range(0, len(q) - LOOKBACK - HORIZON + 1):
        akhir = awal + LOOKBACK
        for p in range(q.shape[1]):
            X.append(np.c_[nilai[awal:akhir, p:p + 1], hari[awal:akhir]])
            H.append(hari[akhir])                           # hari pertama yang diprediksi
            Y.append(nilai[akhir:akhir + HORIZON, p])
    return np.array(X), np.array(H), np.array(Y)


def model_lstm(q: pd.DataFrame, h: int = HORIZON, seeds=(0, 1, 2), epoch: int = 60, ukuran_batch: int = 1024, lr: float = 1e-2,
               kembalikan_model: bool = False):
    """LSTM global: satu jaringan untuk semua produk, input dinormalisasi per produk.

    Hasil adalah rata-rata dari beberapa seed agar tidak bergantung pada keberuntungan inisialisasi.
    """
    import torch
    from torch import nn

    if len(q) < LOOKBACK + HORIZON + 7:
        raise ValueError(f"LSTM butuh minimal {LOOKBACK + HORIZON + 7} hari data, baru ada {len(q)}.")
    assert h == HORIZON, "LSTM dilatih untuk HORIZON hari"

    torch.set_num_threads(1)   # model kecil: 1 thread jauh lebih cepat daripada banyak thread di CPU
    skala = q.mean().values + 1e-6
    X, H, Y = _jendela(q, skala)
    Xt, Ht, Yt = map(torch.tensor, (X, H, Y))

    class Jaringan(nn.Module):
        def __init__(self):
            super().__init__()
            self.lstm = nn.LSTM(input_size=8, hidden_size=32, batch_first=True)
            self.kepala = nn.Sequential(nn.Linear(32 + 7, 32), nn.ReLU(), nn.Linear(32, HORIZON))

        def forward(self, x, hari):
            _, (hn, _) = self.lstm(x)
            return self.kepala(torch.cat([hn[-1], hari], dim=1))

    # Input untuk prediksi: LOOKBACK hari terakhir
    nilai = (q.values / skala).astype(np.float32)
    hari = _fitur_hari(q.index)
    Xp = torch.tensor(np.stack([np.c_[nilai[-LOOKBACK:, p:p + 1], hari[-LOOKBACK:]] for p in range(q.shape[1])]))
    Hp = torch.tensor(np.repeat(_fitur_hari(tanggal_depan(q, 1)), q.shape[1], axis=0))

    hasil, jaringan = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        np.random.seed(seed)
        net = Jaringan()
        opt = torch.optim.Adam(net.parameters(), lr=lr)
        n = len(Xt)
        for _ in range(epoch):
            urutan = torch.randperm(n)
            for i in range(0, n, ukuran_batch):
                b = urutan[i:i + ukuran_batch]
                opt.zero_grad()
                loss = nn.functional.mse_loss(net(Xt[b], Ht[b]), Yt[b])
                loss.backward()
                opt.step()
        net.eval()
        with torch.no_grad():
            hasil.append(net(Xp, Hp).numpy())               # produk x HORIZON
        jaringan.append(net)

    pred = np.mean(hasil, axis=0).T * skala                  # HORIZON x produk
    df = pd.DataFrame(np.clip(pred, 0, None), index=tanggal_depan(q, h), columns=q.columns)
    if kembalikan_model:
        return df, {"state_dicts": [n.state_dict() for n in jaringan], "skala": skala,
                    "produk": list(q.columns), "lookback": LOOKBACK, "horizon": HORIZON}
    return df


MODEL = {
    "rata7": model_rata7,
    "minggu_lalu": model_minggu_lalu,
    "pola_hari": model_pola_hari,
    "lstm": model_lstm,
}


# ---------------------------------------------------------------------------
# Evaluasi
# ---------------------------------------------------------------------------
def metrik(pred: pd.DataFrame, aktual: pd.DataFrame) -> dict:
    """MAE harian (unit), WAPE harian, dan WAPE mingguan (total 7 hari per produk)."""
    pred, aktual = pred.align(aktual, join="inner")
    galat = (pred - aktual).abs()
    mingguan = (pred.sum() - aktual.sum()).abs()
    return {
        "mae_harian": float(galat.values.mean()),
        "wape_harian": float(galat.values.sum() / aktual.values.sum()),
        "wape_mingguan": float(mingguan.sum() / aktual.values.sum()),
    }


def uji_mundur(q: pd.DataFrame, potong: list[int], model=None, verbose: bool = False) -> pd.DataFrame:
    """Uji 'seolah-olah di masa lalu': latih dengan n hari pertama, uji pada 7 hari berikutnya."""
    model = model or list(MODEL)
    baris = []
    for n in potong:
        latih, uji = q.iloc[:n], q.iloc[n:n + HORIZON]
        if len(uji) < HORIZON:
            continue
        for m in model:
            try:
                pred = MODEL[m](latih)
            except ValueError:
                continue
            baris.append({"hari_latih": n, "model": m, **metrik(pred, uji)})
            if verbose:
                print(f"  {n} hari | {m:12s} | WAPE mingguan {baris[-1]['wape_mingguan']:.3f}")
    return pd.DataFrame(baris)


def batas_acak(q: pd.DataFrame) -> dict:
    """Perkiraan galat minimum yang tidak bisa dihilangkan model apa pun karena penjualan bersifat acak.

    Diasumsikan rata-rata tiap produk per hari dalam seminggu diketahui sempurna, lalu dihitung
    galat absolut yang tersisa (dihitung dalam-sampel, jadi ini batas bawah yang optimistis).
    """
    pola = q.groupby(q.index.day_of_week).transform("mean")
    galat = (q - pola).abs()
    mingguan = []
    for awal in range(0, len(q) - 6, 7):
        blok = slice(awal, awal + 7)
        mingguan.append((q.iloc[blok].sum() - pola.iloc[blok].sum()).abs().sum())
    return {
        "wape_harian": float(galat.values.sum() / q.values.sum()),
        "wape_mingguan": float(np.sum(mingguan) / q.iloc[: len(mingguan) * 7].values.sum()),
    }
