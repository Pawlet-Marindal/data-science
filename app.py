"""Dasbor Penjualan Pawlet (Marindal Petshop).

Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE = Path(__file__).parent
FILE_BUKU = BASE / "Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx"
NAMA_HARI = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]

# Palet (dataviz reference palette, mode terang)
BIRU = "#257de0"      # seri utama
ORANYE = "#f47230"    # seri kedua / sorotan
ABU = "#c2c2c2"       # elemen yang tidak disorot
TINTA = "#191919"
TINTA_2 = "#666666"
GRID = "#e7e7e7"

LOGO = Path(__file__).parent / "assets" / "logo.png"
st.set_page_config(page_title="Dasbor Pawlet", page_icon=str(LOGO), layout="wide")
st.logo(str(LOGO), size="large")


# ---------------------------------------------------------------------------
# Format angka
# ---------------------------------------------------------------------------
def rp(x: float) -> str:
    return "Rp " + f"{x:,.0f}".replace(",", ".")


def rp_singkat(x: float) -> str:
    if abs(x) >= 1e9:
        return f"Rp {x / 1e9:,.2f} M".replace(".", ",")
    if abs(x) >= 1e6:
        return f"Rp {x / 1e6:,.1f} jt".replace(".", ",")
    return rp(x)


def angka(x: float) -> str:
    return f"{x:,.0f}".replace(",", ".")


# ---------------------------------------------------------------------------
# Memuat data
# ---------------------------------------------------------------------------
KOLOM_WAJIB = ["transactionId", "tanggal", "nama", "kategori", "qty", "modal", "penjualan", "keuntungan"]


def gabung_tiga_tabel(produk: pd.DataFrame, transaksi: pd.DataFrame, item: pd.DataFrame) -> pd.DataFrame:
    transaksi = transaksi.copy()
    transaksi["tanggal"] = pd.to_datetime(transaksi["tanggal"])
    data = (item.merge(transaksi[["id", "tanggal"]], left_on="transactionId", right_on="id")
                .merge(produk[["id", "nama", "kategori"]], left_on="productId", right_on="id",
                       suffixes=("", "_produk")))
    data["modal"] = data.qty * data.hargaModal
    data["penjualan"] = data.qty * data.hargaJual
    data["keuntungan"] = data.penjualan - data.modal
    return data[KOLOM_WAJIB]


@st.cache_data
def muat_bawaan() -> tuple[pd.DataFrame, pd.DataFrame]:
    produk = pd.read_csv(BASE / "products.csv")
    transaksi = pd.read_csv(BASE / "transactions.csv")
    item = pd.read_csv(BASE / "transaction_items.csv")
    return gabung_tiga_tabel(produk, transaksi, item), produk[["nama", "kategori", "stok"]]


def tanggal_excel(s: pd.Series) -> pd.Series:
    if pd.api.types.is_numeric_dtype(s):
        return pd.to_datetime(s, unit="D", origin="1899-12-30")
    return pd.to_datetime(s, errors="coerce", dayfirst=True)


def baca_template_buku(isi: bytes) -> pd.DataFrame:
    """Membaca sheet Input_Penjualan dari template Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx."""
    buku = pd.read_excel(io.BytesIO(isi), sheet_name=None)
    if "Input_Penjualan" not in buku:
        raise ValueError("Sheet Input_Penjualan tidak ditemukan.")
    df = buku["Input_Penjualan"].dropna(subset=["tanggal", "harga_jual"]).copy()
    df = df[~df["catatan"].astype(str).str.contains("CONTOH", case=False, na=False)]
    if df.empty:
        raise ValueError("Sheet Input_Penjualan belum berisi baris penjualan (baris CONTOH diabaikan).")

    # Pemetaan nama tulisan -> nama baku -> kategori, jika kolom otomatis belum terhitung
    if "Mapping_Variasi" in buku and "Master_Produk" in buku:
        peta = buku["Mapping_Variasi"]
        peta = dict(zip(peta.iloc[:, 0].astype(str).str.strip().str.lower(), peta["nama_standar"]))
        kat = dict(zip(buku["Master_Produk"]["nama_standar"], buku["Master_Produk"]["kategori"]))
        kunci = df["nama_tulisan"].astype(str).str.strip().str.lower()
        df["nama_standar"] = df.get("nama_standar").fillna(kunci.map(peta)) if "nama_standar" in df else kunci.map(peta)
        df["kategori"] = df.get("kategori").fillna(df["nama_standar"].map(kat)) if "kategori" in df else df["nama_standar"].map(kat)

    df["tanggal"] = tanggal_excel(df["tanggal"])
    qty = df["jumlah_hitung"] if "jumlah_hitung" in df else df["jumlah"]
    hasil = pd.DataFrame({
        "transactionId": df["tanggal"].dt.strftime("%Y%m%d") + "-" + df["no_transaksi"].fillna(0).astype(int).astype(str),
        "tanggal": df["tanggal"],
        "nama": df["nama_standar"].fillna(df["nama_tulisan"]),
        "kategori": df["kategori"].fillna("Belum terpeta"),
        "qty": qty.fillna(df["jumlah"]).fillna(1).astype(int),
        "modal": pd.to_numeric(df["harga_modal"], errors="coerce"),
        "penjualan": pd.to_numeric(df["harga_jual"], errors="coerce"),
    })
    hasil["keuntungan"] = hasil.penjualan - hasil.modal
    return hasil.dropna(subset=["tanggal", "penjualan"])


def baca_unggahan(files) -> tuple[pd.DataFrame, pd.DataFrame | None, list[str]]:
    """Mengenali format file unggahan dan mengubahnya ke format standar dasbor."""
    tabel, catatan = {}, []
    for f in files:
        nama = f.name.lower()
        if nama.endswith((".xlsx", ".xls")):
            data = baca_template_buku(f.getvalue())
            catatan.append(f"{f.name}: {len(data)} baris dari sheet Input_Penjualan")
            return data, None, catatan
        df = pd.read_csv(f)
        kolom = set(df.columns)
        if set(KOLOM_WAJIB) - {"transactionId"} <= kolom:
            tabel["bersih"] = df
        elif {"nama", "kategori", "hargaModal"} <= kolom:
            tabel["produk"] = df
        elif {"transactionId", "productId", "qty"} <= kolom:
            tabel["item"] = df
        elif {"id", "tanggal", "totalPenjualan"} <= kolom:
            tabel["transaksi"] = df
        else:
            catatan.append(f"{f.name}: format kolom tidak dikenali, dilewati")

    if "bersih" in tabel:
        df = tabel["bersih"].copy()
        df["tanggal"] = pd.to_datetime(df["tanggal"])
        if "transactionId" not in df:
            df["transactionId"] = np.arange(len(df))
        catatan.append(f"Format data_bersih: {len(df)} baris")
        stok = tabel["produk"][["nama", "kategori", "stok"]] if "produk" in tabel else None
        return df[KOLOM_WAJIB], stok, catatan
    if {"produk", "transaksi", "item"} <= tabel.keys():
        data = gabung_tiga_tabel(tabel["produk"], tabel["transaksi"], tabel["item"])
        catatan.append(f"Format 3 tabel: {len(data)} baris item")
        return data, tabel["produk"][["nama", "kategori", "stok"]], catatan
    raise ValueError("Unggah data_bersih.csv, atau products.csv + transactions.csv + transaction_items.csv, "
                     "atau file template Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx.")


@st.cache_data
def muat_buku(isi: bytes | None) -> dict[str, pd.DataFrame] | None:
    if isi is None:
        if not FILE_BUKU.exists():
            return None
        isi = FILE_BUKU.read_bytes()
    buku = pd.read_excel(io.BytesIO(isi), sheet_name=None)
    if "Rekap_Halaman" not in buku:
        return None
    return buku


# ---------------------------------------------------------------------------
# Gaya grafik
# ---------------------------------------------------------------------------
def gaya(fig: go.Figure, tinggi: int = 320, legenda: bool = False) -> go.Figure:
    fig.update_layout(
        height=tinggi,
        margin=dict(l=8, r=8, t=36, b=8),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(family='system-ui, -apple-system, "Segoe UI", sans-serif', color=TINTA_2, size=13),
        title_font=dict(color=TINTA, size=15),
        hoverlabel=dict(bgcolor="#ffffff", bordercolor=GRID, font_color=TINTA),
        showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, title_text=""),
        barcornerradius=4,
        bargap=0.3,
    )
    fig.update_xaxes(showgrid=False, linecolor=ABU, ticks="")
    fig.update_yaxes(gridcolor=GRID, zeroline=False, linecolor=ABU)
    return fig


KONFIG = {"displayModeBar": False, "locale": "id"}


def tampil(fig: go.Figure):
    st.plotly_chart(fig, width="stretch", config=KONFIG)


# ---------------------------------------------------------------------------
# Sidebar: sumber data
# ---------------------------------------------------------------------------
st.sidebar.title("Pawlet")
st.sidebar.caption("Dasbor penjualan Marindal Petshop")
sumber = st.sidebar.radio("Sumber data", ["Data bawaan (simulasi)", "Unggah file"])

data_stok: pd.DataFrame | None
buku_unggah: bytes | None = None
if sumber == "Unggah file":
    files = st.sidebar.file_uploader(
        "Pilih file", type=["csv", "xlsx"], accept_multiple_files=True,
        help="Format yang diterima: (1) data_bersih.csv, (2) products.csv + transactions.csv + "
             "transaction_items.csv, atau (3) template Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx "
             "yang sheet Input_Penjualan-nya sudah diisi.")
    if not files:
        st.info("Unggah file di sidebar untuk memperbarui data. Format yang diterima dijelaskan pada ikon ❔ di atas tombol unggah.")
        st.stop()
    try:
        data, data_stok, catatan = baca_unggahan(files)
    except Exception as e:  # noqa: BLE001 - tampilkan pesan yang bisa dipahami pengguna
        st.error(f"File tidak bisa dibaca: {e}")
        st.stop()
    for c in catatan:
        st.sidebar.success(c)
    buku_unggah = next((f.getvalue() for f in files if f.name.lower().endswith(".xlsx")), None)
    label_data = "data unggahan"
else:
    data, data_stok = muat_bawaan()
    label_data = "data simulasi"

# ---------------------------------------------------------------------------
# Judul dan filter (satu baris di atas grafik)
# ---------------------------------------------------------------------------
st.title("Dasbor Penjualan Marindal Petshop")
if sumber.startswith("Data bawaan"):
    st.caption("Sumber: data transaksi **simulasi** (1 Juni sampai 29 Agustus 2026) yang polanya dicocokkan dengan "
               "buku penjualan asli. Harga produk sudah dikonfirmasi pemilik toko. Data primer dari buku ada di tab "
               "**Buku Asli**.")

tgl_min, tgl_max = data.tanggal.min().date(), data.tanggal.max().date()
f1, f2, f3, f4 = st.columns([1.1, 1.4, 1.6, 2.2])
preset = f1.selectbox("Periode", ["Semua data", "7 hari terakhir", "30 hari terakhir", "Bulan terakhir", "Pilih sendiri"])
if preset == "Pilih sendiri":
    rentang = f2.date_input("Rentang tanggal", (tgl_min, tgl_max), min_value=tgl_min, max_value=tgl_max)
    awal, akhir = (rentang[0], rentang[-1]) if isinstance(rentang, (tuple, list)) else (rentang, rentang)
else:
    akhir = tgl_max
    awal = {"Semua data": tgl_min,
            "7 hari terakhir": tgl_max - pd.Timedelta(days=6),
            "30 hari terakhir": tgl_max - pd.Timedelta(days=29),
            "Bulan terakhir": tgl_max.replace(day=1)}[preset]
    awal = max(awal, tgl_min)
    f2.text_input("Rentang tanggal", f"{awal:%d %b %Y} – {akhir:%d %b %Y}", disabled=True)

semua_kat = sorted(data.kategori.unique())
pilih_kat = f3.multiselect("Kategori", semua_kat, placeholder="Semua kategori")
opsi_produk = sorted(data[data.kategori.isin(pilih_kat)].nama.unique()) if pilih_kat else sorted(data.nama.unique())
pilih_produk = f4.multiselect("Produk", opsi_produk, placeholder="Semua produk")


def saring(df: pd.DataFrame, a, b) -> pd.DataFrame:
    m = (df.tanggal.dt.date >= a) & (df.tanggal.dt.date <= b)
    if pilih_kat:
        m &= df.kategori.isin(pilih_kat)
    if pilih_produk:
        m &= df.nama.isin(pilih_produk)
    return df[m]


d = saring(data, awal, akhir)
if d.empty:
    st.warning("Tidak ada transaksi untuk filter ini. Coba ubah periode, kategori, atau produk.")
    st.stop()

hari_periode = (akhir - awal).days + 1
sblm = saring(data, awal - pd.Timedelta(days=hari_periode), awal - pd.Timedelta(days=1))

# ---------------------------------------------------------------------------
# Tab
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab_pred, tab4, tab5 = st.tabs(
    ["📊 Ringkasan", "🏷️ Produk & Kategori", "📦 Stok", "🔮 Prediksi", "📒 Buku Asli", "🗂️ Data"])

# ---- Tab 1: Ringkasan ------------------------------------------------------
with tab1:
    def ringkas(df):
        p, k = df.penjualan.sum(), df.keuntungan.sum()
        n_hari = df.tanggal.dt.date.nunique()
        return {"penjualan": p, "keuntungan": k, "margin": k / p * 100 if p else 0,
                "transaksi": df.transactionId.nunique(), "per_hari": p / n_hari if n_hari else 0}

    now = ringkas(d)
    prev = ringkas(sblm) if not sblm.empty else None

    def delta(kunci, persen=True):
        if prev is None or not prev[kunci]:
            return None
        if kunci == "margin":
            return f"{now[kunci] - prev[kunci]:+.1f} poin"
        return f"{(now[kunci] / prev[kunci] - 1) * 100:+.1f}%"

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total penjualan", rp_singkat(now["penjualan"]), delta("penjualan"), border=True)
    k2.metric("Keuntungan kotor", rp_singkat(now["keuntungan"]), delta("keuntungan"), border=True)
    k3.metric("Margin", f"{now['margin']:.1f}%".replace(".", ","), delta("margin"), border=True)
    k4.metric("Jumlah transaksi", angka(now["transaksi"]), delta("transaksi"), border=True)
    k5.metric("Penjualan per hari", rp_singkat(now["per_hari"]), delta("per_hari"), border=True)
    st.caption(f"Perubahan dibandingkan {hari_periode} hari sebelumnya." if prev is not None
               else "Tidak ada data periode sebelumnya untuk perbandingan.")

    c1, c2 = st.columns([2, 1])
    with c1:
        satuan = st.segmented_control("Tampilkan per", ["Hari", "Minggu", "Bulan"], default="Hari")
        frek = {"Hari": "D", "Minggu": "W-MON", "Bulan": "MS"}[satuan or "Hari"]
        tren = d.set_index("tanggal")[["penjualan", "keuntungan"]].resample(frek, label="left", closed="left").sum().reset_index()
        fig = go.Figure(go.Scatter(
            x=tren.tanggal, y=tren.penjualan, mode="lines+markers" if len(tren) < 40 else "lines",
            line=dict(color=BIRU, width=2), marker=dict(size=8),
            hovertemplate="%{x|%d %b %Y}<br>Penjualan: Rp %{y:,.0f}<extra></extra>"))
        fig.update_layout(title=f"Penjualan per {satuan.lower() if satuan else 'hari'}", hovermode="x unified")
        fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
        tampil(gaya(fig))
    with c2:
        st.write("")
        st.write("")
        fig = go.Figure(go.Scatter(
            x=tren.tanggal, y=tren.keuntungan, mode="lines", line=dict(color=ORANYE, width=2),
            hovertemplate="%{x|%d %b %Y}<br>Keuntungan: Rp %{y:,.0f}<extra></extra>"))
        fig.update_layout(title="Keuntungan kotor", hovermode="x unified")
        fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
        tampil(gaya(fig))

    # Hari dalam seminggu
    harian = d.groupby(d.tanggal.dt.date).penjualan.sum()
    harian.index = pd.to_datetime(harian.index)
    per_hari = harian.groupby(harian.index.day_of_week).mean().reindex(range(7))
    rata = harian.mean()
    warna = [ORANYE if v == per_hari.max() else (BIRU if v >= rata else ABU) for v in per_hari.fillna(0)]
    fig = go.Figure(go.Bar(
        x=NAMA_HARI, y=per_hari.values, marker_color=warna,
        customdata=((per_hari / rata - 1) * 100).values,
        hovertemplate="%{x}<br>Rata-rata: Rp %{y:,.0f}<br>%{customdata:+.1f}% dari rata-rata<extra></extra>"))
    fig.add_hline(y=rata, line=dict(color=TINTA_2, width=1),
                  annotation_text=f"rata-rata {rp_singkat(rata)}", annotation_position="top left",
                  annotation_font_color=TINTA_2)
    fig.update_layout(title="Rata-rata penjualan menurut hari")
    fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
    tampil(gaya(fig, 300))
    hari_top = NAMA_HARI[int(per_hari.idxmax())]
    hari_sepi = NAMA_HARI[int(per_hari.idxmin())]
    st.caption(f"Biru: di atas rata-rata. Abu-abu: di bawah rata-rata. Oranye: hari teramai (**{hari_top}**). "
               f"Hari paling sepi: **{hari_sepi}**, cocok untuk restok atau promo.")

# ---- Tab 2: Produk & Kategori ----------------------------------------------
with tab2:
    per_kat = d.groupby("kategori").agg(penjualan=("penjualan", "sum"), keuntungan=("keuntungan", "sum")).sort_values("penjualan")
    per_kat["porsi"] = per_kat.penjualan / per_kat.penjualan.sum() * 100
    per_kat["margin"] = per_kat.keuntungan / per_kat.penjualan * 100

    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(
            y=per_kat.index, x=per_kat.penjualan, orientation="h", marker_color=BIRU,
            text=[f"{p:.0f}%" for p in per_kat.porsi], textposition="outside", cliponaxis=False,
            textfont_color=TINTA_2,
            customdata=np.c_[per_kat.porsi, per_kat.margin],
            hovertemplate="%{y}<br>Penjualan: Rp %{x:,.0f}<br>Porsi: %{customdata[0]:.1f}%"
                          "<br>Margin: %{customdata[1]:.1f}%<extra></extra>"))
        fig.update_layout(title="Penjualan per kategori")
        fig.update_xaxes(tickprefix="Rp ", tickformat="~s", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        tampil(gaya(fig, 40 + 34 * len(per_kat)))

    per_produk = d.groupby(["nama", "kategori"]).agg(qty=("qty", "sum"), penjualan=("penjualan", "sum"),
                                                    keuntungan=("keuntungan", "sum")).reset_index()
    per_produk["margin"] = per_produk.keuntungan / per_produk.penjualan * 100
    with c2:
        n_top = st.slider("Jumlah produk teratas", 5, 20, 10)
        top = per_produk.nlargest(n_top, "penjualan").sort_values("penjualan")
        fig = go.Figure(go.Bar(
            y=top.nama, x=top.penjualan, orientation="h", marker_color=BIRU,
            customdata=np.c_[top.qty, top.margin, top.kategori],
            hovertemplate="%{y}<br>%{customdata[2]}<br>Penjualan: Rp %{x:,.0f}<br>Terjual: %{customdata[0]:,} unit"
                          "<br>Margin: %{customdata[1]:.1f}%<extra></extra>"))
        fig.update_layout(title=f"{n_top} produk dengan penjualan terbesar")
        fig.update_xaxes(tickprefix="Rp ", tickformat="~s", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        tampil(gaya(fig, 40 + 28 * n_top))

    # Laku tapi margin tipis
    st.subheader("Produk laku dengan margin tipis")
    med_qty, med_margin = per_produk.qty.median(), per_produk.margin.median()
    sorot = (per_produk.qty >= med_qty) & (per_produk.margin < med_margin)
    fig = go.Figure()
    for flag, warna, nama in [(False, ABU, "Produk lain"), (True, ORANYE, "Laku, margin di bawah median")]:
        sub = per_produk[sorot == flag]
        fig.add_trace(go.Scatter(
            x=sub.qty, y=sub.margin, mode="markers", name=nama,
            marker=dict(size=10, color=warna, line=dict(color="#ffffff", width=2)),
            customdata=np.c_[sub.nama, sub.penjualan],
            hovertemplate="<b>%{customdata[0]}</b><br>Terjual: %{x:,} unit<br>Margin: %{y:.1f}%"
                          "<br>Penjualan: Rp %{customdata[1]:,.0f}<extra></extra>"))
    fig.add_vline(x=med_qty, line=dict(color=ABU, width=1))
    fig.add_hline(y=med_margin, line=dict(color=ABU, width=1))
    fig.update_layout(title="Jumlah terjual vs margin per produk")
    fig.update_xaxes(title="Jumlah terjual (unit)", showgrid=True, gridcolor=GRID)
    fig.update_yaxes(title="Margin (%)", ticksuffix="%")
    tampil(gaya(fig, 380, legenda=True))
    tabel_sorot = (per_produk[sorot].sort_values("margin")
                   .rename(columns={"nama": "Produk", "kategori": "Kategori", "qty": "Terjual",
                                    "penjualan": "Penjualan (Rp)", "margin": "Margin (%)"})
                   [["Produk", "Kategori", "Terjual", "Penjualan (Rp)", "Margin (%)"]])
    st.dataframe(tabel_sorot, hide_index=True, width="stretch",
                 column_config={"Penjualan (Rp)": st.column_config.NumberColumn(format="localized"),
                                "Margin (%)": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Garis abu-abu adalah median. Produk di kanan bawah sering terjual tetapi untungnya tipis, "
               "jadi harga jualnya layak dicek ulang.")

    # Simulasi kenaikan modal
    st.subheader("Simulasi kenaikan harga modal")
    s1, s2 = st.columns([1, 2])
    naik = s1.slider("Harga modal naik (%)", 0, 30, 10)
    modal, jual, untung = d.modal.sum(), d.penjualan.sum(), d.keuntungan.sum()
    untung_baru = untung - modal * naik / 100
    perlu = naik / 100 * modal / jual * 100
    with s2:
        m1, m2 = st.columns(2)
        m1.metric("Keuntungan jika harga jual tetap", rp_singkat(untung_baru),
                  f"{(untung_baru / untung - 1) * 100:+.1f}%" if untung else None, border=True)
        m2.metric("Kenaikan harga jual agar untung tetap", f"{perlu:.1f}%".replace(".", ","), border=True)
    st.caption("Asumsi: jumlah barang terjual tidak berubah. Rumus: kenaikan harga jual = kenaikan modal × (modal ÷ penjualan).")

# ---- Tab 3: Stok -------------------------------------------------------------
with tab3:
    st.subheader("Rata-rata penjualan harian dan stok minimum")
    s1, s2 = st.columns(2)
    tunggu = s1.number_input("Waktu tunggu pesanan (hari)", 1, 30, 3,
                             help="Lama barang datang setelah dipesan ke distributor. Sudah dikonfirmasi pemilik: 3 hari.")
    layanan = s2.select_slider("Tingkat keamanan stok", ["90%", "95%", "99%"], value="95%",
                               help="Makin tinggi, makin kecil peluang kehabisan stok, tetapi stok pengaman makin banyak.")
    z = {"90%": 1.28, "95%": 1.65, "99%": 2.33}[layanan]

    dd = saring(data, awal, akhir)
    hari = pd.date_range(dd.tanggal.min(), dd.tanggal.max())
    qty_harian = dd.pivot_table(index="tanggal", columns="nama", values="qty", aggfunc="sum").reindex(hari).fillna(0)
    stok_df = pd.DataFrame({"rata": qty_harian.mean(), "sd": qty_harian.std().fillna(0)})
    stok_df["minimum"] = np.ceil(stok_df.rata * tunggu + z * stok_df.sd * np.sqrt(tunggu)).astype(int)
    if data_stok is not None:
        stok_df = stok_df.join(data_stok.set_index("nama")["stok"])
        stok_df["cukup_hari"] = (stok_df.stok / stok_df.rata.replace(0, np.nan)).round(0)
        stok_df["status"] = np.where(stok_df.stok <= stok_df.minimum, "⚠️ Perlu pesan", "✅ Aman")
        n_pesan = int((stok_df.stok <= stok_df.minimum).sum())
        if n_pesan:
            st.warning(f"⚠️ {n_pesan} produk stoknya sudah di bawah stok minimum. Segera pesan ulang.")
        else:
            st.success("✅ Semua produk masih di atas stok minimum.")
    else:
        st.info("Data stok tidak tersedia pada file unggahan. Tabel hanya menampilkan rata-rata penjualan dan stok minimum.")

    tampil_stok = stok_df.sort_values("cukup_hari" if "cukup_hari" in stok_df else "rata",
                                      ascending="cukup_hari" in stok_df).reset_index(names="Produk")
    kolom = {"rata": "Terjual per hari", "sd": "Simpangan", "minimum": "Stok minimum",
             "stok": "Stok sekarang", "cukup_hari": "Cukup untuk (hari)", "status": "Status"}
    st.dataframe(tampil_stok.rename(columns=kolom), hide_index=True, width="stretch", height=420,
                 column_config={"Terjual per hari": st.column_config.NumberColumn(format="%.1f"),
                                "Simpangan": st.column_config.NumberColumn(format="%.1f")})
    st.caption("Stok minimum = rata-rata terjual per hari × waktu tunggu + stok pengaman untuk hari ramai "
               "(z × simpangan × √waktu tunggu). Jika stok menyentuh angka ini, pesan ulang ke distributor. "
               + ("Stok sekarang diambil dari data simulasi produk." if sumber.startswith("Data bawaan") else ""))

# ---- Tab 4: Buku asli (data primer) ----------------------------------------
with tab4:
    buku = muat_buku(buku_unggah)
    if buku is None:
        st.info("File Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx tidak ditemukan. Unggah file tersebut untuk melihat data primer.")
    else:
        st.caption("Data primer dari foto buku penjualan Marindal Petshop (sheet Rekap_Halaman, Master_Produk, Mapping_Variasi).")
        rek = buku["Rekap_Halaman"].dropna(subset=["halaman_foto"]).copy()
        rek = rek[rek.halaman_foto.astype(str).str.startswith("Foto")]
        for c in ["modal_tertulis", "laba_tertulis", "jual_tertulis"]:
            rek[c] = pd.to_numeric(rek[c], errors="coerce")
        lengkap = rek.dropna(subset=["jual_tertulis", "laba_tertulis"])

        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Halaman buku terbaca", f"{len(lengkap)} dari {len(rek)}", border=True)
        b2.metric("Rata-rata penjualan per halaman", rp_singkat(lengkap.jual_tertulis.mean()), border=True)
        b3.metric("Rata-rata laba per halaman", rp_singkat(lengkap.laba_tertulis.mean()), border=True)
        b4.metric("Margin buku asli", f"{lengkap.laba_tertulis.sum() / lengkap.jual_tertulis.sum() * 100:.1f}%".replace(".", ","),
                  border=True)

        c1, c2 = st.columns([3, 2])
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Bar(x=rek.halaman_foto, y=rek.modal_tertulis, name="Modal", marker_color=BIRU,
                                 hovertemplate="%{x}<br>Modal: Rp %{y:,.0f}<extra></extra>"))
            fig.add_trace(go.Bar(x=rek.halaman_foto, y=rek.laba_tertulis, name="Laba", marker_color=ORANYE,
                                 marker_line=dict(color="#ffffff", width=2),
                                 hovertemplate="%{x}<br>Laba: Rp %{y:,.0f}<extra></extra>"))
            fig.update_layout(barmode="stack", title="Modal + laba = penjualan per halaman buku")
            fig.update_yaxes(tickprefix="Rp ", tickformat="~s")
            tampil(gaya(fig, 340, legenda=True))
            st.caption("Foto 3 buram: hanya modal yang terbaca.")
        with c2:
            if not sumber.startswith("Data bawaan"):
                st.write("")
            else:
                harian_sim = data.groupby(data.tanggal.dt.date).agg(p=("penjualan", "sum"), k=("keuntungan", "sum"))
                banding = pd.DataFrame({
                    "Buku asli": [rp(lengkap.jual_tertulis.mean()), rp(lengkap.jual_tertulis.min()),
                                  rp(lengkap.jual_tertulis.max()),
                                  f"{lengkap.laba_tertulis.sum() / lengkap.jual_tertulis.sum() * 100:.1f}%"],
                    "Data simulasi": [rp(harian_sim.p.mean()), rp(harian_sim.p.min()), rp(harian_sim.p.max()),
                                      f"{harian_sim.k.sum() / harian_sim.p.sum() * 100:.1f}%"],
                }, index=["Rata-rata penjualan/hari", "Terendah", "Tertinggi", "Margin"])
                st.markdown("**Kecocokan data simulasi dengan buku asli**")
                st.dataframe(banding, width="stretch")
                st.caption("Satu halaman buku dianggap satu hari penjualan. Rata-rata dan margin data simulasi "
                           "berada dalam rentang buku asli.")

        if "Master_Produk" in buku:
            mp = buku["Master_Produk"].dropna(subset=["nama_standar"])
            c1, c2 = st.columns(2)
            with c1:
                kat = mp.kategori.value_counts().sort_values()
                fig = go.Figure(go.Bar(y=kat.index, x=kat.values, orientation="h", marker_color=BIRU,
                                       hovertemplate="%{y}<br>%{x} produk<extra></extra>"))
                fig.update_layout(title=f"Katalog: {len(mp)} produk per kategori")
                fig.update_xaxes(showgrid=True, gridcolor=GRID)
                tampil(gaya(fig, 40 + 30 * len(kat)))
            with c2:
                if "jumlah_variasi" in mp:
                    var = mp.nlargest(10, "jumlah_variasi").sort_values("jumlah_variasi")
                    fig = go.Figure(go.Bar(y=var.nama_standar, x=var.jumlah_variasi, orientation="h",
                                           marker_color=BIRU,
                                           hovertemplate="%{y}<br>%{x} cara penulisan berbeda<extra></extra>"))
                    fig.update_layout(title="Produk dengan variasi tulisan terbanyak")
                    fig.update_xaxes(showgrid=True, gridcolor=GRID, dtick=1)
                    tampil(gaya(fig, 40 + 30 * len(var)))
                    st.caption("Makin banyak variasi tulisan, makin rawan salah catat di buku. "
                               "Aplikasi Pawlet mengatasinya dengan memilih produk dari daftar.")

# ---- Tab Prediksi ------------------------------------------------------------
DIR_PRED = BASE / "prediksi"
WARNA_MODEL = {"pola_hari": BIRU, "lstm": ORANYE, "rata7": "#00b894", "minggu_lalu": "#f2a600"}
LABEL_MODEL = {"rata7": "Rata-rata 7 hari", "minggu_lalu": "Sama dengan minggu lalu",
               "pola_hari": "Rata-rata × pola hari", "lstm": "LSTM"}


@st.cache_data
def muat_prediksi(_ubah: float):
    baca = lambda n: pd.read_csv(DIR_PRED / n) if (DIR_PRED / n).exists() else None  # noqa: E731
    return (baca("prediksi_mingguan.csv"), baca("prediksi_terbaru.csv"),
            baca("riwayat_latih.csv"), baca("akurasi_terealisasi.csv"))


@st.cache_data
def hitung_batas_acak(df: pd.DataFrame) -> float:
    import prediksi as P
    return P.batas_acak(P.buat_deret(df))["wape_mingguan"]


with tab_pred:
    f_cek = DIR_PRED / "riwayat_latih.csv"
    if not f_cek.exists():
        st.info("Belum ada hasil prediksi. Jalankan `python latih_ulang.py` di folder proyek, lalu muat ulang halaman ini.")
    else:
        mingguan, harian_pred, riwayat, realisasi = muat_prediksi(f_cek.stat().st_mtime)
        run = riwayat.iloc[-1]
        terpilih = run.model_terpilih
        tgl_pred = pd.to_datetime(harian_pred.tanggal)

        st.subheader("Perkiraan jumlah terjual 7 hari ke depan")
        st.caption(
            f"Model dilatih dengan **{int(run.jumlah_hari)} hari** data sampai **{run.data_sampai}**, "
            f"memprediksi **{tgl_pred.min():%d %b} – {tgl_pred.max():%d %b %Y}**. "
            f"Model dipilih otomatis setiap latih ulang: yang galatnya paling kecil pada 7 hari terakhir. "
            f"Kali ini terpilih: **{LABEL_MODEL.get(terpilih, terpilih)}**.")

        real_pakai = realisasi[realisasi.dipakai] if realisasi is not None and not realisasi.empty else None
        p1, p2, p3 = st.columns(3)
        p1.metric("Total perkiraan 7 hari", f"{angka(mingguan.prediksi_7hari.sum())} unit", border=True)
        p2.metric("Model yang dipakai", LABEL_MODEL.get(terpilih, terpilih), border=True)
        if real_pakai is not None and len(real_pakai):
            p3.metric("Rata-rata meleset (total mingguan)", f"±{real_pakai.wape_mingguan.mean() * 100:.0f}%",
                      help="Rata-rata selisih antara perkiraan total seminggu per produk dan penjualan sebenarnya, "
                           f"dari {len(real_pakai)} minggu yang sudah bisa dinilai.", border=True)

        # Tabel per produk (ikut filter kategori/produk di atas)
        tabel = mingguan.copy()
        if pilih_kat:
            tabel = tabel[tabel.kategori.isin(pilih_kat)]
        if pilih_produk:
            tabel = tabel[tabel.nama.isin(pilih_produk)]
        if data_stok is not None:
            tabel = tabel.merge(data_stok[["nama", "stok"]], on="nama", how="left")
            tabel["status"] = np.where(tabel.stok < tabel.atas, "⚠️ Bisa kurang", "✅ Cukup")
        tabel["rentang"] = tabel.bawah.astype(str) + " – " + tabel.atas.astype(str)
        kolom = ["nama", "kategori", "prediksi_7hari", "rentang"] + (["stok", "status"] if "stok" in tabel else [])
        st.dataframe(
            tabel[kolom].rename(columns={"nama": "Produk", "kategori": "Kategori", "prediksi_7hari": "Perkiraan 7 hari",
                                         "rentang": "Rentang 80%", "stok": "Stok sekarang", "status": "Stok vs perkiraan"}),
            hide_index=True, width="stretch", height=360,
            column_config={"Perkiraan 7 hari": st.column_config.NumberColumn(format="%.0f unit")})
        st.caption("Rentang 80%: dalam 8 dari 10 minggu, penjualan sebenarnya diperkirakan jatuh di rentang ini. "
                   "\"Bisa kurang\" berarti stok sekarang lebih kecil dari batas atas perkiraan.")

        # Grafik satu produk: riwayat + perkiraan
        produk_pilihan = st.selectbox("Lihat detail produk", mingguan.nama.tolist())
        riw = data[data.nama == produk_pilihan].groupby(data.tanggal.dt.normalize()).qty.sum()
        if len(riw):
            riw = riw.reindex(pd.date_range(riw.index.min(), riw.index.max()), fill_value=0).tail(28)
        pp = harian_pred[harian_pred.nama == produk_pilihan].assign(tanggal=lambda x: pd.to_datetime(x.tanggal))
        sd = np.sqrt(float(run.phi) * pp.prediksi.clip(lower=0))
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=list(pp.tanggal) + list(pp.tanggal[::-1]),
                                 y=list(pp.prediksi + 1.28 * sd) + list((pp.prediksi - 1.28 * sd).clip(lower=0)[::-1]),
                                 fill="toself", fillcolor="rgba(244,114,48,0.15)", line=dict(width=0),
                                 hoverinfo="skip", name="Rentang 80%"))
        fig.add_trace(go.Scatter(x=riw.index, y=riw.values, mode="lines", name="Terjual (data)",
                                 line=dict(color=BIRU, width=2),
                                 hovertemplate="%{x|%a %d %b}<br>Terjual: %{y} unit<extra></extra>"))
        fig.add_trace(go.Scatter(x=pp.tanggal, y=pp.prediksi, mode="lines+markers", name="Perkiraan",
                                 line=dict(color=ORANYE, width=2), marker=dict(size=8),
                                 hovertemplate="%{x|%a %d %b}<br>Perkiraan: %{y:.1f} unit<extra></extra>"))
        fig.update_layout(title=f"{produk_pilihan}: 28 hari terakhir dan perkiraan 7 hari", hovermode="x unified")
        fig.update_yaxes(title="Unit per hari", rangemode="tozero")
        tampil(gaya(fig, 340, legenda=True))

        # Apakah makin akurat?
        st.subheader("Apakah prediksi makin akurat seiring data bertambah?")
        if realisasi is None or realisasi.empty:
            st.info("Belum ada minggu yang bisa dinilai. Akurasi muncul setelah minggu yang diprediksi sudah lewat dan "
                    "latih ulang dijalankan lagi.")
        else:
            batas = hitung_batas_acak(data)
            fig = go.Figure()
            for m in ["pola_hari", "lstm", "rata7", "minggu_lalu"]:
                sub = realisasi[realisasi.model == m].sort_values("jumlah_hari")
                if sub.empty:
                    continue
                fig.add_trace(go.Scatter(
                    x=sub.jumlah_hari, y=sub.wape_mingguan * 100, mode="lines+markers", name=LABEL_MODEL[m],
                    line=dict(color=WARNA_MODEL[m], width=2), marker=dict(size=8),
                    hovertemplate=f"{LABEL_MODEL[m]}<br>Dilatih dengan %{{x}} hari<br>Meleset %{{y:.1f}}%<extra></extra>"))
            fig.add_hline(y=batas * 100, line=dict(color=TINTA_2, width=1),
                          annotation_text=f"batas acak ≈ {batas * 100:.0f}%", annotation_position="bottom right",
                          annotation_font_color=TINTA_2)
            fig.update_layout(title="Galat total mingguan per produk pada minggu berikutnya (makin rendah makin baik)")
            fig.update_xaxes(title="Jumlah hari data saat model dilatih")
            fig.update_yaxes(title="Meleset (%)", ticksuffix="%", rangemode="tozero")
            tampil(gaya(fig, 380, legenda=True))

            ringkas = (realisasi.groupby("model")
                       .agg(minggu=("data_sampai", "nunique"), mae=("mae_harian", "mean"),
                            wape_h=("wape_harian", "mean"), wape_m=("wape_mingguan", "mean"))
                       .sort_values("wape_m"))
            ringkas["terpilih"] = riwayat.model_terpilih.value_counts().reindex(ringkas.index).fillna(0).astype(int)
            ringkas.index = [LABEL_MODEL.get(i, i) for i in ringkas.index]
            st.dataframe(
                ringkas.rename(columns={"minggu": "Minggu dinilai", "mae": "Meleset per hari (unit)",
                                        "wape_h": "Meleset harian (%)", "wape_m": "Meleset mingguan (%)",
                                        "terpilih": "Kali terpilih"})
                       .assign(**{"Meleset harian (%)": lambda x: x["Meleset harian (%)"] * 100,
                                  "Meleset mingguan (%)": lambda x: x["Meleset mingguan (%)"] * 100}),
                width="stretch",
                column_config={c: st.column_config.NumberColumn(format="%.1f")
                               for c in ["Meleset per hari (unit)", "Meleset harian (%)", "Meleset mingguan (%)"]})
            jenis = set(realisasi.jenis)
            st.caption(
                ("**Catatan jujur:** titik-titik di grafik ini berasal dari *simulasi* data yang bertambah "
                 "(model dilatih ulang tiap 7 hari memakai data simulasi), belum dari pemakaian nyata. "
                 if "simulasi" in jenis else "") +
                "Data simulasi hanya berisi pola akhir pekan dan rata-rata tiap produk, tanpa tren, sehingga model "
                "sederhana *Rata-rata × pola hari* sudah hampir menyentuh batas acak, dan LSTM tidak bisa jauh lebih baik. "
                "Garis *Rata-rata 7 hari* dan *Sama dengan minggu lalu* berimpit karena total mingguannya selalu sama. "
                "Dengan data transaksi asli yang punya tren atau musim, LSTM berpeluang lebih unggul. Karena itu model "
                "dipilih ulang otomatis setiap latih ulang.")

# ---- Tab 5: Data -----------------------------------------------------------
with tab5:
    st.subheader(f"Data transaksi ({label_data}, sesuai filter)")
    tampil_data = d.sort_values("tanggal").assign(tanggal=lambda x: x.tanggal.dt.date)
    st.dataframe(tampil_data, hide_index=True, width="stretch", height=420)
    st.download_button("⬇️ Unduh CSV", tampil_data.to_csv(index=False).encode("utf-8"),
                       file_name=f"pawlet_{awal:%Y%m%d}_{akhir:%Y%m%d}.csv", mime="text/csv")
    st.markdown(
        "**Cara memperbarui data:** pilih *Unggah file* di sidebar, lalu unggah salah satu format berikut.\n"
        "1. `data_bersih.csv` dari notebook analisis.\n"
        "2. `products.csv`, `transactions.csv`, dan `transaction_items.csv` sekaligus (format ekspor database).\n"
        "3. `Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx` yang sheet `Input_Penjualan`-nya sudah diisi dari buku.")
