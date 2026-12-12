"""
validasi_data_baru.py — Memeriksa & menguji model dengan data laptop terbaru
yang dikumpulkan sendiri oleh kelompok.

Kenapa tidak langsung ditambahkan ke dataset training?
- Dataset Kaggle berisi laptop generasi 2016-2018 (harga dikonversi ke Rupiah
  nilai uang sekarang). Laptop baru 2026 memakai teknologi yang sama sekali
  berbeda (mis. Intel Core Ultra, RTX 40/50), sehingga mencampurnya begitu saja
  membuat arti setiap fitur tidak konsisten.
- Yang jujur dilakukan: memakai data baru sebagai DATA UJI TAMBAHAN
  ("harga pasar terkini"), lalu melaporkan seberapa jauh model meleset.
  Jika kelak datanya cukup banyak (ratusan baris), barulah layak dilatih ulang.

Cara pakai:
    1. Salin data/template_data_baru.csv -> data/data_baru.csv
    2. Isi satu baris per laptop (format kolom sama dengan dataset Kaggle,
       panduan lengkap di data/PANDUAN_DATA_BARU.md). WAJIB isi harga Rupiah,
       tanggal harga, dan link sumber (toko resmi / marketplace).
    3. Dari folder backend:
           python -m ml.validasi_data_baru data/data_baru.csv
       Hasil: tabel di terminal + outputs/hasil_data_baru.json
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from ml.config import FOLDER_OUTPUT, Z_95
from ml.evaluation import cakupan_interval, evaluasi_prediksi
from ml.preprocessing import KOLOM_WAJIB, PEMETAAN_KOLOM, bersihkan_data, ekstrak_fitur, target_log

# Kolom tambahan khusus data baru (selain kolom dataset Kaggle)
KOLOM_SUMBER = ["Tanggal_Harga", "Sumber_URL"]
# Urutan kolom template = kolom asli dataset Kaggle + harga Rupiah + sumber
KOLOM_TEMPLATE = [
    "Company", "Product", "TypeName", "Inches", "ScreenResolution", "CPU_Company", "CPU_Type",
    "CPU_Frequency (GHz)", "RAM (GB)", "Memory", "GPU_Company", "GPU_Type", "OpSys", "Weight (kg)",
    "Price (IDR)", *KOLOM_SUMBER,
]


def periksa_data_baru(df_mentah: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Memeriksa setiap baris; baris bermasalah dibuang dengan alasan tercatat.

    Mengembalikan (data yang lolos dengan nama kolom internal, daftar masalah).
    Jika ada kolom yang tidak ada sama sekali, langsung melempar ValueError.
    """
    df = df_mentah.rename(columns={k: v for k, v in PEMETAAN_KOLOM.items() if k in df_mentah.columns})
    hilang = [k for k in [*KOLOM_WAJIB, *KOLOM_SUMBER] if k not in df.columns]
    if hilang:
        raise ValueError(f"Kolom tidak ditemukan: {hilang}. Pakai header dari data/template_data_baru.csv.")

    masalah: list[dict] = []
    lolos: list[int] = []
    for i, baris in df.iterrows():
        nama = f"{baris.get('Company', '?')} {baris.get('Product', '?')}"
        alasan = []
        harga = pd.to_numeric(baris["Harga_Rp"], errors="coerce")
        if not (np.isfinite(harga) and harga > 0):
            alasan.append("harga Rupiah kosong / bukan angka positif")
        tanggal = pd.to_datetime(baris["Tanggal_Harga"], errors="coerce", format="%Y-%m-%d")
        if pd.isna(tanggal):
            alasan.append("Tanggal_Harga harus berformat YYYY-MM-DD")
        elif tanggal.date() > date.today():
            alasan.append("Tanggal_Harga di masa depan")
        if not str(baris["Sumber_URL"]).startswith(("http://", "https://")):
            alasan.append("Sumber_URL harus berupa link http(s) ke halaman produk")
        if not alasan:
            # parsing spesifikasi memakai fungsi yang SAMA dengan training
            try:
                ekstrak_fitur(df.loc[[i]])
            except Exception as e:  # format kolom spesifikasi salah
                alasan.append(f"format spesifikasi tidak terbaca ({type(e).__name__}: {e})")
        if alasan:
            masalah.append({"baris_csv": int(i) + 2, "laptop": nama, "alasan": alasan})
        else:
            lolos.append(i)

    bersih = df.loc[lolos].reset_index(drop=True)
    bersih["Harga_Rp"] = pd.to_numeric(bersih["Harga_Rp"])
    # aturan cakupan yang sama dengan training (CPU harus Intel/AMD)
    bersih, luar = bersihkan_data(bersih)
    masalah += [{"baris_csv": None, "laptop": f"{d['company']} {d['product']}", "alasan": [d["alasan"]]} for d in luar]
    return bersih, masalah


def uji_model(df_bersih: pd.DataFrame, model, rmse_log_cv: float) -> dict:
    """Prediksi setiap laptop baru dan hitung metrik seperti pada data uji."""
    F = ekstrak_fitur(df_bersih)
    y_log = target_log(df_bersih)
    y_log_pred = model.predict_log(F)
    per_laptop = [
        {
            "laptop": f"{b['Company']} {b['Product']}",
            "seri": str(F.at[i, "Seri"]),
            "tanggal_harga": str(b["Tanggal_Harga"]),
            "sumber": str(b["Sumber_URL"]),
            "harga_aktual_rp": float(np.exp(y_log[i])),
            "prediksi_rp": float(np.exp(y_log_pred[i])),
            "selisih_persen": float((np.exp(y_log_pred[i]) / np.exp(y_log[i]) - 1) * 100),
        }
        for i, b in df_bersih.iterrows()
    ]
    return {
        "jumlah": len(df_bersih),
        "metrik": evaluasi_prediksi(y_log, y_log_pred),
        "interval": cakupan_interval(y_log, y_log_pred, rmse_log_cv, Z_95),
        # rata-rata selisih bertanda: positif = model cenderung menebak lebih MAHAL
        "bias_rata_rata_persen": float(np.mean([p["selisih_persen"] for p in per_laptop])),
        "per_laptop": per_laptop,
    }


def _muat_model_aktif():
    from db.database import ambil_sessionmaker
    from app.layanan_prediksi import muat_model_aktif

    with ambil_sessionmaker()() as session:
        aktif = muat_model_aktif(session)
    if aktif is None:
        sys.exit("Belum ada model aktif. Jalankan dulu: python -m ml.train")
    return aktif


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("csv", type=Path, help="CSV data baru (format data/template_data_baru.csv)")
    args = parser.parse_args(argv)

    bersih, masalah = periksa_data_baru(pd.read_csv(args.csv))
    for m in masalah:
        print(f"[DILEWATI] baris {m['baris_csv']}: {m['laptop']} -> {'; '.join(m['alasan'])}")
    if bersih.empty:
        sys.exit("Tidak ada baris yang lolos pemeriksaan.")

    aktif = _muat_model_aktif()
    hasil = uji_model(bersih, aktif.model, aktif.rmse_log_cv)
    hasil.update({"file": str(args.csv), "model": aktif.info(), "baris_dilewati": masalah})

    for p in hasil["per_laptop"]:
        print(f"{p['laptop'][:40]:40s} aktual Rp{p['harga_aktual_rp']:>14,.0f}  prediksi Rp{p['prediksi_rp']:>14,.0f}  ({p['selisih_persen']:+.1f}%)")
    m = hasil["metrik"]
    print(
        f"\n{hasil['jumlah']} laptop | MAE Rp{m['mae']:,.0f} | MAPE {m['mape']:.1f}% | bias {hasil['bias_rata_rata_persen']:+.1f}% "
        f"| di dalam rentang ~95%: {hasil['interval']['cakupan_uji_persen']:.1f}%"
    )
    FOLDER_OUTPUT.mkdir(exist_ok=True)
    tujuan = FOLDER_OUTPUT / "hasil_data_baru.json"
    tujuan.write_text(json.dumps(hasil, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Disimpan: {tujuan}")


if __name__ == "__main__":
    main()
