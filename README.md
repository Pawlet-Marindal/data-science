# Pawlet: Data Science

Bagian Data Science dari **Pawlet**, aplikasi pencatatan penjualan untuk Marindal Petshop (UMKM). Tim Capstone A26-CS061, Asah 2026.

Isi repo ini:
- **Analisis data penjualan**: pengolahan data, jawaban pertanyaan bisnis, temuan, rekomendasi, dan pemeriksaan ketepatan (`Pawlet_Analisis_Data.ipynb`).
- **Dasbor interaktif Streamlit** untuk memantau penjualan, produk, stok, dan prediksi (`app.py`). Versi online: https://pawlet-dasbor.streamlit.app
- **Prediksi penjualan 7 hari ke depan**: perbandingan model sederhana dengan LSTM, serta skrip latih ulang berkala (`Pawlet_Prediksi_Penjualan.ipynb`, `prediksi.py`, `latih_ulang.py`).
- **Data siap pakai** untuk tim Full-stack dan AI, beserta penjelasan kolomnya.

> **Penting:** semua data transaksi di sini adalah **data simulasi (dummy)**, bukan data asli toko. Polanya sudah dicocokkan dengan total halaman buku asli (rata-rata penjualan harian dan margin sekitar 15%). Harga produk dan waktu tunggu pesanan sudah dikonfirmasi pemilik toko.

Repo terkait: [frontend](https://github.com/Pawlet-Marindal/frontend), [backend](https://github.com/Pawlet-Marindal/backend), [ai-service](https://github.com/Pawlet-Marindal/ai-service).

## Mulai cepat

```bash
# sekali saja: buat environment dan pasang library
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe -r requirements.txt

# jalankan dasbor
.venv/Scripts/python.exe -m streamlit run app.py
```

## Daftar file

| File | Isi | Satu baris = |
|---|---|---|
| `products.csv` | Katalog 79 produk | satu produk |
| `transactions.csv` | 12.135 transaksi, 1 Juni sampai 29 Agustus 2026 | satu transaksi (struk) |
| `transaction_items.csv` | 20.075 baris barang dalam transaksi | satu produk dalam satu transaksi |
| `rekap_harian.csv` | Total per hari (90 hari) | satu tanggal |
| `data_bersih.csv` | Gabungan ketiga tabel di atas, siap dianalisis (dibuat oleh notebook) | satu produk dalam satu transaksi |
| `Digitalisasi_Pembukuan_Penjualan_Pawlet.xlsx` | Data primer dari foto buku: master produk, variasi tulisan nama produk, rekap total 6 halaman. **Tidak disertakan di repo** karena berisi data asli toko. Minta ke tim jika dibutuhkan; notebook dan dasbor tetap berjalan tanpa file ini. | lihat sheet `Data_Dictionary` |
| `Pawlet_Analisis_Data.ipynb` | Notebook analisis: pengolahan data, jawaban pertanyaan bisnis, temuan, dan pemeriksaan ketepatan | |

## Kolom `data_bersih.csv`

| Kolom | Tipe | Keterangan |
|---|---|---|
| `transactionId` | integer | ID transaksi, sama dengan `transactions.id` |
| `productId` | integer | ID produk, sama dengan `products.id` |
| `qty` | integer | Jumlah unit yang dibeli |
| `hargaModal` | rupiah | Harga modal per unit |
| `hargaJual` | rupiah | Harga jual per unit |
| `subtotalModal`, `subtotalJual`, `subtotalLaba` | rupiah | Subtotal dari skrip pembuat data |
| `tanggal` | tanggal | Tanggal transaksi (`YYYY-MM-DD`) |
| `bulan` | teks | Bulan transaksi (`YYYY-MM`), untuk rekap bulanan |
| `nama` | teks | Nama produk baku |
| `kategori` | teks | Kategori produk |
| `modal` | rupiah | `qty x hargaModal` |
| `penjualan` | rupiah | `qty x hargaJual` |
| `keuntungan` | rupiah | `penjualan - modal` (keuntungan kotor, bukan laba bersih) |

## Cara memakai

**Python (pandas)**

```python
import pandas as pd

data = pd.read_csv("data_bersih.csv", parse_dates=["tanggal"])

# Rekap bulanan
data.groupby("bulan")[["penjualan", "modal", "keuntungan"]].sum()

# 10 produk terlaris
data.groupby("nama").penjualan.sum().nlargest(10)
```

**Menjalankan ulang notebook**

```bash
# sekali saja: buat environment dan pasang library
uv venv .venv --python 3.12
uv pip install --python .venv/Scripts/python.exe pandas matplotlib openpyxl jupyter

# jalankan notebook dari awal sampai akhir
.venv/Scripts/python.exe -m jupyter nbconvert --to notebook --execute --inplace Pawlet_Analisis_Data.ipynb
```

Di Google Colab: buka notebook, jalankan sel pertama, lalu unggah `products.csv`, `transactions.csv`, `transaction_items.csv`, `rekap_harian.csv`, dan file xlsx.

## Kesesuaian dengan database backend

| File / kolom di sini | Tabel / kolom MySQL backend |
|---|---|
| `products.nama`, `kategori`, `hargaModal`, `hargaJual`, `stok` | `products.name`, `category`, `cost_price`, `selling_price`, `stock` |
| `transactions.tanggal`, `totalModal`, `totalPenjualan`, `totalKeuntungan` | `transactions.created_at`, `total_cost`, `total_sales`, `total_profit` |
| `transaction_items.qty`, `hargaModal`, `hargaJual` | `transaction_items` (qty dan harga snapshot per baris) |

Aturan hitung sama dengan backend dan chatbot: **keuntungan = penjualan - modal**. Di backend, hanya transaksi berstatus `active` yang dihitung. Data dummy ini tidak berisi transaksi `voided`.

## Hasil utama (ringkas)

- Penjualan rata-rata sekitar Rp 6,4 juta per hari dengan margin sekitar 15%.
- Makanan kering kucing menyumbang sekitar 49% penjualan. Produk teratas: Cat Choize Adult.
- Sabtu dan Minggu sekitar 16% lebih ramai dari hari kerja. Kamis paling sepi.
- Modal naik 10% dengan harga jual tetap membuat keuntungan turun sekitar 56%. Kenaikan harga jual sekitar 8,5% sudah cukup untuk menutupnya.
- Notebook juga menghitung stok minimum (titik pesan ulang) per produk, dengan waktu tunggu pesanan 3 hari (sudah dikonfirmasi pemilik toko). Angka ini bisa dipakai untuk notifikasi stok menipis di aplikasi.

## Pemeriksaan ketepatan

Notebook bagian 7 menjalankan 8 cek otomatis, dan semuanya LULUS. Di antaranya: total item sama dengan total transaksi, total per transaksi cocok satu per satu, `rekap_harian.csv` sama dengan penjumlahan per tanggal, serta tidak ada harga jual di bawah modal. Data dummy juga dibandingkan dengan total 5 halaman buku asli yang terbaca jelas.

Harga modal dan harga jual per produk sudah dikonfirmasi pemilik toko. Label `asumsi` di kolom `sumberHarga` hanya menandai bahwa harga itu awalnya diperkirakan tim. Waktu tunggu pesanan 3 hari, yang dipakai untuk menghitung stok minimum, juga sudah dikonfirmasi.

## Dasbor (Streamlit)

Versi online: **https://pawlet-dasbor.streamlit.app**

> Dasbor di-hosting gratis di Streamlit Community Cloud. Jika muncul halaman "app is asleep", klik **Yes, get this app back up!** dan tunggu sekitar 1 menit.

Menjalankan di komputer sendiri:

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app.py
```

Tab yang tersedia: Ringkasan (KPI dan tren), Produk & Kategori (kontribusi, margin, simulasi kenaikan modal), Stok (stok minimum), Prediksi (perkiraan 7 hari), Buku Asli (data primer dari foto buku), dan Data (tabel dan unduh CSV). Data bisa diperbarui lewat **Unggah file** di sidebar, dengan format `data_bersih.csv`, tiga CSV dari database, atau template xlsx buku.

## Prediksi penjualan 7 hari ke depan

Menjawab saran mentor ("prediksi beberapa hari ke depan" dan "coba LSTM"). Detail ada di `Pawlet_Prediksi_Penjualan.ipynb`.

| File | Isi |
|---|---|
| `prediksi.py` | Empat model (rata-rata 7 hari, sama dengan minggu lalu, rata-rata × pola hari, LSTM global PyTorch), metrik, dan uji mundur |
| `latih_ulang.py` | Skrip latih ulang berkala: memilih model terbaik, memprediksi 7 hari, mencatat akurasi terealisasi |
| `prediksi/prediksi_mingguan.csv` | Perkiraan total 7 hari per produk beserta rentang 80% (dibaca dasbor) |
| `prediksi/akurasi_terealisasi.csv` | Prediksi lama dibandingkan dengan penjualan yang sudah terjadi |
| `prediksi/riwayat_latih.csv` | Catatan setiap latih ulang dan model yang terpilih |

```bash
uv pip install --python .venv/Scripts/python.exe -r requirements-ml.txt   # sekali saja (PyTorch)
.venv/Scripts/python.exe latih_ulang.py                                     # jalankan berkala, misalnya tiap Senin
```

**Hasil (jujur, pada data simulasi):**

| Model | WAPE mingguan | MAE harian |
|---|---|---|
| Rata-rata × pola hari | 20,8% | 2,05 unit |
| LSTM | 20,8% | 2,04 unit |
| Rata-rata 7 hari | 27,2% | 2,16 unit |
| Sama dengan minggu lalu | 27,2% | 2,83 unit |

- LSTM dan model sederhana *Rata-rata × pola hari* seri. Keduanya dekat batas acak (sekitar 19%), yaitu galat yang tidak bisa dihilangkan model apa pun pada data ini.
- Galat tidak menurun seiring data bertambah, karena data simulasi hanya berisi rata-rata tiap produk dan efek akhir pekan, tanpa tren. Pada data asli hal ini bisa berbeda, dan `akurasi_terealisasi.csv` disiapkan untuk membuktikannya.
- Model dipilih ulang otomatis setiap latih ulang. LSTM tetap diterapkan, tetapi hanya dipakai ketika memang lebih akurat.
- Rentang 80% terbukti memuat penjualan sebenarnya pada sekitar 84% produk-minggu.

## Catatan

Transaksi di sini masih simulasi. Setelah data transaksi asli tersedia dari aplikasi Pawlet, jalankan ulang notebook dengan data tersebut.
