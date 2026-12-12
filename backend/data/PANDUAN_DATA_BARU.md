# Panduan mengisi data laptop terbaru

File `template_data_baru.csv` berisi header kolom saja. Salin menjadi `data_baru.csv`, isi **satu baris per laptop** dari sumber nyata (toko resmi, marketplace, situs produsen), lalu jalankan dari folder `backend`:

```powershell
.\.venv\Scripts\python.exe -m ml.validasi_data_baru data/data_baru.csv
```

Skrip memeriksa setiap baris. Baris yang formatnya salah dilewati dan alasannya ditampilkan. Setelah itu skrip memprediksi harga setiap laptop dengan model aktif dan menghitung MAE, MAPE, bias, serta persentase harga yang jatuh di dalam rentang ~95%. Hasilnya disimpan di `outputs/hasil_data_baru.json`.

> **Jangan mengarang data.** Setiap baris wajib punya `Tanggal_Harga` dan `Sumber_URL` agar bisa dicek ulang dosen. Data ini dipakai sebagai **data uji tambahan**, bukan dicampur ke data latih (alasannya di bagian akhir).

## Format kolom

Formatnya sama dengan dataset Kaggle, supaya diproses dengan fungsi parsing yang sama dengan training. Contoh nilai di bawah diambil dari baris dataset asli.

| Kolom | Isi | Contoh format |
|---|---|---|
| `Company` | Merek | `Asus`, `Lenovo`, `HP`, `Dell` |
| `Product` | Nama produk lengkap. **Seri diambil dari kata pertama**, jadi tulis serinya di depan | `ROG Strix G16`, `ThinkPad X1 Carbon`, `IdeaPad Slim 3` |
| `TypeName` | Salah satu dari: `Notebook`, `Ultrabook`, `Gaming`, `2 in 1 Convertible`, `Workstation`, `Netbook` | `Gaming` |
| `Inches` | Ukuran layar (inci) | `15.6` |
| `ScreenResolution` | Teks resolusi, harus memuat `LEBARxTINGGI`; tambahkan `IPS Panel` / `Touchscreen` bila ada | `IPS Panel Full HD 1920x1080` |
| `CPU_Company` | `Intel` atau `AMD` (selain itu di luar cakupan model) | `Intel` |
| `CPU_Type` | Nama prosesor | `Core i7 7700HQ`, `Ryzen 5 2500U` |
| `CPU_Frequency (GHz)` | Clock dasar (base clock) | `2.8` |
| `RAM (GB)` | Angka saja | `16` |
| `Memory` | Penyimpanan, gabungkan dengan `+` | `512GB SSD`, `256GB SSD +  1TB HDD` |
| `GPU_Company` | `Intel`, `Nvidia`, atau `AMD` | `Nvidia` |
| `GPU_Type` | Nama GPU | `GeForce GTX 1060` |
| `OpSys` | Sistem operasi | `Windows 10`, `No OS`, `Linux`, `macOS` |
| `Weight (kg)` | Berat (kg) | `2.2` |
| `Price (IDR)` | Harga Rupiah, angka bulat tanpa titik | `18999000` |
| `Tanggal_Harga` | Tanggal harga dicatat, format `YYYY-MM-DD` | `2026-12-10` |
| `Sumber_URL` | Link halaman produk | `https://...` |

## Kenapa tidak langsung dimasukkan ke data training?

1. **Generasi teknologi berbeda.** Dataset berisi laptop 2016–2018. Laptop 2026 memakai CPU/GPU yang tidak ada di data latih (mis. Intel Core Ultra, RTX 40/50). Model hanya melihat kategori CPU dan clock, jadi tidak bisa membedakan "Core i7 generasi 7" dengan "Core i7 generasi 14".
2. **Tingkat harga berbeda.** Harga dataset adalah harga 2018 yang dikonversi ke nilai uang sekarang. Harga toko 2026 adalah harga pasar barang baru.
3. **Jumlah kecil.** Beberapa puluh baris baru dibanding 1.274 baris lama hampir tidak mengubah model, tetapi bisa membuat data latih tidak konsisten.

Karena itu, hasil `validasi_data_baru` dilaporkan sebagai uji "seberapa jauh model 2018 meleset terhadap harga pasar sekarang". Bias positif berarti model menebak terlalu mahal (laptop baru dengan spesifikasi sama sekarang lebih murah). Jika kelak terkumpul ratusan baris dengan rentang merek dan tipe yang lengkap, data baru layak dilatih sebagai model terpisah.
