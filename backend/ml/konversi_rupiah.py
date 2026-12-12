"""
konversi_rupiah.py — Membuat dataset berharga Rupiah dari dataset Kaggle (euro).

    data/laptop_price.csv       -> dataset asli Kaggle, harga dalam euro (tingkat harga ~2018)
    data/laptop_price_idr.csv   -> dataset yang dipakai model, ditambah kolom "Price (IDR)"

Rumus untuk setiap laptop:
    Harga (Rp) = Harga (€, ~2018) × faktor inflasi zona euro × kurs EUR→IDR

    faktor inflasi = HICP terkini / rata-rata HICP 2018   (sumber: Eurostat via FRED)
    kurs           = Rp per €                              (sumber: XE)
Keduanya beserta sumber & tanggalnya tercatat di data/penyesuaian_harga.json.
Hasil dibulatkan ke ribuan rupiah terdekat.

Catatan untuk laporan:
- Kolom euro asli tetap disimpan agar konversi bisa ditelusuri.
- Karena model memakai ln(harga), mengalikan SEMUA harga dengan bilangan yang
  sama hanya menggeser intersep: MAPE, R², dan koefisien fitur tidak berubah;
  MAE & RMSE hanya berpindah satuan ke Rupiah.
- Harga ini adalah "harga 2018 dalam nilai uang sekarang", bukan harga pasar
  laptop baru saat ini.

Cara menjalankan (dari folder backend):
    python -m ml.konversi_rupiah
"""

from __future__ import annotations

import pandas as pd

from ml.config import FOLDER_DATA, info_penyesuaian_harga

SUMBER = FOLDER_DATA / "laptop_price.csv"
TUJUAN = FOLDER_DATA / "laptop_price_idr.csv"


def konversi(df: pd.DataFrame, faktor_inflasi: float, kurs: float) -> pd.DataFrame:
    """Menambahkan kolom "Price (IDR)" (dibulatkan ke Rp1.000 terdekat)."""
    hasil = df.copy()
    harga_idr = hasil["Price (Euro)"].astype(float) * faktor_inflasi * kurs
    hasil["Price (IDR)"] = (harga_idr / 1000).round().astype("int64") * 1000
    return hasil


def main() -> None:
    info = info_penyesuaian_harga()
    df = pd.read_csv(SUMBER)
    hasil = konversi(df, info["faktor_inflasi"], info["kurs_eur_idr"])
    hasil.to_csv(TUJUAN, index=False)
    print(
        f"{len(hasil)} baris ditulis ke {TUJUAN.name} | faktor inflasi {info['faktor_inflasi']:.4f} "
        f"| kurs Rp{info['kurs_eur_idr']:,.0f}/€ | contoh: €{df['Price (Euro)'].iloc[0]:,.2f} -> "
        f"Rp{hasil['Price (IDR)'].iloc[0]:,}"
    )


if __name__ == "__main__":
    main()
