"""
layanan_prediksi.py — Memuat model aktif dan menghitung prediksi harga.

Alur satu prediksi (dipanggil oleh POST /api/predict):
    input form (sudah divalidasi Pydantic)
      -> fitur_dari_input()           : hitung PPI & fitur log2 (rumus sama dgn training)
      -> model.predict_log()          : y_hat = ln(harga Rupiah)
      -> exp(y_hat)                   : harga dalam Rupiah (model dilatih langsung dalam Rupiah)
      -> exp(y_hat ± 1,96·RMSE_log)   : rentang perkiraan
      -> ÷ kurs EUR→IDR               : setara euro sekarang (info tambahan)
      -> ÷ faktor inflasi             : setara euro tingkat harga dataset (~2018)
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np
from sqlalchemy.orm import Session

from db import repository
from ml.config import VERSI_FORMAT_MODEL, Z_95
from ml.model import ModelHargaLaptop
from ml.preprocessing import KATEGORI_LAINNYA, fitur_dari_input

# Nama tampilan untuk grafik kontribusi fitur
LABEL_FITUR = {
    "Company": "Merek",
    "TypeName": "Tipe laptop",
    "Inches": "Ukuran layar",
    "Ram_log2": "RAM",
    "Weight": "Berat",
    "CPU_GHz": "Frekuensi CPU",
    "PPI": "Kerapatan piksel (PPI)",
    "SSD_log2": "SSD",
    "HDD_log2": "HDD",
    "Flash_log2": "Flash storage",
    "Touchscreen": "Layar sentuh",
    "IPS": "Panel IPS",
    "CPU_Kategori": "Kategori CPU",
    "GPU_Merek": "Merek GPU",
    "OS": "Sistem operasi",
    "Seri": "Seri produk",
    "Polinomial": "Suku polinomial (kuadrat & interaksi)",
}
LABEL_SATUAN_ASLI = {
    "Inches": ("Ukuran layar", "inci"),
    "Ram": ("RAM", "GB"),
    "Weight": ("Berat", "kg"),
    "CPU_GHz": ("Frekuensi CPU", "GHz"),
    "Lebar_px": ("Lebar resolusi", "piksel"),
    "Tinggi_px": ("Tinggi resolusi", "piksel"),
    "PPI": ("Kerapatan piksel", "PPI"),
    "SSD_GB": ("SSD", "GB"),
    "HDD_GB": ("HDD", "GB"),
    "Flash_GB": ("Flash storage", "GB"),
}


@dataclass
class ModelAktif:
    """Model yang sedang dipakai API, beserta identitasnya di database."""

    id: int
    nomor_versi: int
    nama_model: str
    label: str
    dibuat_pada: str | None
    rmse_log_cv: float
    model: ModelHargaLaptop

    def info(self) -> dict:
        return {
            "id": self.id,
            "nomor_versi": self.nomor_versi,
            "nama_model": self.nama_model,
            "label": self.label,
            "dibuat_pada": self.dibuat_pada,
            "rmse_log_cv": self.rmse_log_cv,
        }


def muat_model_aktif(session: Session) -> ModelAktif | None:
    """Membaca baris model aktif dari database lalu memuat file .joblib-nya."""
    versi = repository.ambil_model_aktif(session)
    if versi is None:
        return None
    paket = joblib.load(repository.path_absolut(versi.path_file))
    if paket.get("versi_format", 1) != VERSI_FORMAT_MODEL:
        raise ValueError(
            f"File model aktif berformat lama (versi {paket.get('versi_format', 1)}, "
            f"dibutuhkan {VERSI_FORMAT_MODEL}: target Rupiah + fitur seri). Jalankan ulang: python -m ml.train"
        )
    return ModelAktif(
        id=versi.id,
        nomor_versi=versi.training_run_id,
        nama_model=versi.nama_model,
        label=versi.label,
        dibuat_pada=versi.dibuat_pada.isoformat() if versi.dibuat_pada else None,
        rmse_log_cv=float(paket["rmse_log_cv"]),
        model=paket["model"],
    )


def _peringatan(model: ModelHargaLaptop, data: dict) -> list[str]:
    """Catatan jika input berada di luar pengalaman data latih model."""
    pesan = []
    pp = model.preprocessor
    for kolom, (bawah, atas) in getattr(pp, "rentang_latih_", {}).items():
        if kolom not in data:
            continue
        nilai = float(data[kolom])
        if nilai < bawah or nilai > atas:
            nama, satuan = LABEL_SATUAN_ASLI.get(kolom, (kolom, ""))
            pesan.append(
                f"{nama} {nilai:g} {satuan} di luar rentang data latih ({bawah:g}–{atas:g} {satuan}); "
                "prediksi merupakan ekstrapolasi dan kurang dapat dipercaya."
            )
    for kolom in pp.fitur_kategori:
        nilai = str(data[kolom])
        if nilai not in pp.kategori_[kolom]:
            if KATEGORI_LAINNYA in pp.kategori_[kolom]:
                perlakuan = f"kelompok '{KATEGORI_LAINNYA}'"
            else:
                perlakuan = f"kategori acuan '{pp.kategori_acuan_[kolom]}'"
            pesan.append(
                f"'{nilai}' jarang muncul di data latih (kurang dari {pp.min_frekuensi} data), "
                f"sehingga model memperlakukannya sebagai {perlakuan}."
            )
    for duplikat in pp.kolom_duplikat_:
        fitur, kategori = duplikat["dibuang"].split("=", 1)
        if str(data.get(fitur)) == kategori:
            pesan.append(
                f"{fitur} = {kategori} selalu muncul bersama {duplikat['identik_dengan']} di data latih, "
                f"sehingga efeknya sudah termasuk dalam {duplikat['identik_dengan']}."
            )
    return pesan


def proyeksi_harga(
    harga_rp: float,
    rentang_rp: tuple[float, float],
    bulan: int,
    inflasi_tahunan_persen: float,
    perubahan_kurs_tahunan_persen: float,
) -> dict:
    """Simulasi skenario harga beberapa bulan ke depan (BUKAN prediksi model ML).

    Dataset tidak punya kolom waktu (setiap laptop hanya punya satu harga),
    sehingga model tidak bisa mempelajari tren harga. Yang bisa dilakukan
    secara jujur adalah menghitung "jika asumsi ini benar, harganya menjadi":

        harga(t) = harga_sekarang × (1 + inflasi)^(t/12) × (1 + perubahan_kurs)^(t/12)

    - inflasi              : kenaikan harga barang dalam euro per tahun (asumsi)
    - perubahan_kurs       : perubahan Rupiah per euro per tahun (asumsi;
                             positif = Rupiah melemah sehingga harga naik)
    - t                    : bulan ke depan (0 = sekarang)
    Rentang ~95% ikut dikalikan faktor yang sama (ketidakpastian model tetap).
    """
    laju_inflasi = 1 + inflasi_tahunan_persen / 100
    laju_kurs = 1 + perubahan_kurs_tahunan_persen / 100
    titik = []
    for t in range(bulan + 1):
        faktor = (laju_inflasi * laju_kurs) ** (t / 12)
        titik.append(
            {
                "bulan": t,
                "faktor": faktor,
                "harga_rp": harga_rp * faktor,
                "bawah_rp": rentang_rp[0] * faktor,
                "atas_rp": rentang_rp[1] * faktor,
            }
        )
    return {
        "jenis": "simulasi skenario, bukan prediksi model",
        "rumus": "harga(t) = harga_sekarang × (1 + inflasi)^(t/12) × (1 + perubahan_kurs)^(t/12)",
        "asumsi": {
            "inflasi_tahunan_persen": inflasi_tahunan_persen,
            "perubahan_kurs_tahunan_persen": perubahan_kurs_tahunan_persen,
        },
        "titik": titik,
        "perubahan_total_persen": (titik[-1]["faktor"] - 1) * 100,
    }


def hitung_prediksi(aktif: ModelAktif, data: dict, penyesuaian: dict) -> dict:
    """Menghitung harga, rentang, kontribusi fitur, dan peringatan.

    `data` memakai nama kolom internal (Company, Ram, SSD_GB, ...).
    `penyesuaian` berisi faktor_inflasi & kurs_eur_idr (lihat ml/config.py),
    hanya untuk menampilkan padanan euro.
    """
    F = fitur_dari_input(data)
    y_log = float(aktif.model.predict_log(F)[0])
    s = aktif.rmse_log_cv
    faktor = float(penyesuaian["faktor_inflasi"])
    kurs = float(penyesuaian["kurs_eur_idr"])

    idr = float(np.exp(y_log))
    bawah = float(np.exp(y_log - Z_95 * s))
    atas = float(np.exp(y_log + Z_95 * s))

    kontribusi = aktif.model.kontribusi(F)
    for item in kontribusi["fitur"]:
        item["label"] = LABEL_FITUR.get(item["fitur"], item["fitur"])

    pp = aktif.model.preprocessor
    return {
        "harga_idr": idr,
        "rentang_idr": [bawah, atas],
        "harga_sekarang_eur": idr / kurs,
        "rentang_sekarang_eur": [bawah / kurs, atas / kurs],
        "harga_dataset_eur": idr / (kurs * faktor),
        "rentang_dataset_eur": [bawah / (kurs * faktor), atas / (kurs * faktor)],
        "prediksi_log": y_log,
        "rentang": {
            "metode": "exp(ln_harga_prediksi ± 1,96 × RMSE_log hasil 5-Fold CV)",
            "z": Z_95,
            "rmse_log_cv": s,
        },
        "kontribusi": {
            **kontribusi,
            "acuan": {
                "kategori": dict(pp.kategori_acuan_),
                "keterangan": (
                    "Laptop acuan: semua fitur numerik bernilai rata-rata data latih, tanpa layar "
                    "sentuh & IPS, dan semua kategori = kategori acuan."
                ),
            },
        },
        "peringatan": _peringatan(aktif.model, data),
        "penyesuaian_harga": penyesuaian,
        "fitur_turunan": {"PPI": float(F["PPI"].iloc[0])},
    }
