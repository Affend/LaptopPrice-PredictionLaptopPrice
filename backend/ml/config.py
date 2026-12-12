"""
config.py — Satu tempat untuk semua pengaturan pipeline & aplikasi.

Nilai bisa diubah tanpa menyentuh kode, lewat variabel lingkungan atau file
`.env` (lihat .env.example di root proyek). Contoh:
    KURS_EUR_IDR=20500
    DATABASE_URL=postgresql+psycopg://user:pass@localhost:5432/laptopprice
"""

from __future__ import annotations

import json
import os
import shutil
from functools import lru_cache
from pathlib import Path

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Lokasi folder penting (dihitung relatif terhadap file ini, jadi aman
# dijalankan dari folder mana pun)
FOLDER_BACKEND = Path(__file__).resolve().parent.parent
FOLDER_PROYEK = FOLDER_BACKEND.parent
FOLDER_DATA = FOLDER_BACKEND / "data"
FOLDER_MODEL = FOLDER_BACKEND / "models"
FOLDER_OUTPUT = FOLDER_BACKEND / "outputs"
# Snapshot database + model untuk deploy serverless (dibuat oleh ml/snapshot.py)
FOLDER_SNAPSHOT = FOLDER_BACKEND / "snapshot"


def _url_database_bawaan() -> str:
    """Alamat database jika DATABASE_URL tidak diisi.

    - Biasa (laptop / tanpa Docker): file SQLite backend/laptopprice.db.
    - Di Vercel (variabel VERCEL diisi otomatis oleh Vercel): sistem file
      hanya bisa ditulis di /tmp, jadi snapshot database disalin ke sana
      (sekali per instance) lalu dipakai. Riwayat prediksi tersimpan selama
      instance itu hidup, lalu kembali kosong saat instance baru dibuat.
    """
    if os.environ.get("VERCEL"):
        folder = Path(os.environ.get("FOLDER_DB_SEMENTARA", "/tmp"))
        tujuan = folder / "laptopprice.db"
        sumber = FOLDER_SNAPSHOT / "laptopprice.db"
        if not tujuan.exists() and sumber.exists():
            folder.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(sumber, tujuan)
        return f"sqlite:///{tujuan.as_posix()}"
    return f"sqlite:///{(FOLDER_BACKEND / 'laptopprice.db').as_posix()}"

# ---------------------------------------------------------------------------
# Konstanta eksperimen (sengaja TIDAK bisa diubah lewat .env agar hasil yang
# dilaporkan selalu bisa diulang persis sama)
# ---------------------------------------------------------------------------
RANDOM_STATE = 42          # benih acak untuk split & K-Fold -> hasil bisa direproduksi
UKURAN_DATA_UJI = 0.2      # 20% data uji, 80% data latih
JUMLAH_FOLD = 5            # 5-Fold Cross Validation
Z_95 = 1.96                # nilai z untuk rentang kepercayaan ~95% (distribusi normal)
# Versi format file model. Naikkan jika arti prediksi/fitur berubah, agar model
# lama tidak terpakai diam-diam:
#   1 = target ln(harga euro), tanpa fitur seri
#   2 = target ln(harga Rupiah) + fitur seri produk
VERSI_FORMAT_MODEL = 2


class Pengaturan(BaseSettings):
    """Pengaturan yang boleh diubah lewat variabel lingkungan / .env."""

    model_config = SettingsConfigDict(
        env_file=(FOLDER_PROYEK / ".env", FOLDER_BACKEND / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        # variabel yang ada tapi kosong (mis. KURS_EUR_IDR= dari docker-compose)
        # dianggap tidak diisi, sehingga nilai default yang dipakai
        env_ignore_empty=True,
    )

    # Database: default SQLite (file lokal) agar bisa jalan tanpa Docker;
    # di Vercel memakai salinan snapshot di /tmp (lihat _url_database_bawaan)
    database_url: str = Field(default_factory=_url_database_bawaan)

    # Lokasi dataset
    path_dataset: Path = FOLDER_DATA / "laptop_price_idr.csv"  # harga Rupiah (ml/konversi_rupiah.py)
    path_penyesuaian_harga: Path = FOLDER_DATA / "penyesuaian_harga.json"

    # Kurs & penyesuaian harga. Jika dikosongkan, nilai diambil dari
    # data/penyesuaian_harga.json (yang mencantumkan sumber dan tanggalnya).
    kurs_eur_idr: float | None = None
    faktor_inflasi: float | None = None

    # Origin frontend yang boleh memanggil API (CORS), dipisah koma
    # (port 3001 dipakai frontend dev bila port 3000 sedang dipakai Docker)
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000,http://localhost:3001"
    # Regex origin tambahan. Bawaan: website Vercel proyek ini beserta preview
    # deployment-nya, agar website online bisa memanggil backend lewat tunnel.
    cors_origin_regex: str | None = r"https://laptopprice-predictionlaptopprice(-[a-z0-9-]+)?\.vercel\.app"

    @field_validator("database_url")
    @classmethod
    def _normalisasi_url_database(cls, url: str) -> str:
        """Penyedia hosting (Render, Railway, Neon, Supabase, ...) biasanya memberi
        alamat 'postgres://...' atau 'postgresql://...'. SQLAlchemy perlu nama
        driver-nya, jadi diubah menjadi 'postgresql+psycopg://...'."""
        for awalan in ("postgres://", "postgresql://"):
            if url.startswith(awalan):
                return "postgresql+psycopg://" + url[len(awalan):]
        return url


@lru_cache
def ambil_pengaturan() -> Pengaturan:
    return Pengaturan()


def info_penyesuaian_harga(pengaturan: Pengaturan | None = None) -> dict:
    """Menghitung faktor inflasi & kurs yang dipakai, beserta sumbernya.

    faktor_inflasi = indeks HICP terkini / rata-rata indeks HICP tahun dasar

    Contoh: jika rata-rata indeks 2018 = 80 dan indeks terkini = 104, maka
    barang seharga 100 euro pada 2018 kira-kira setara 130 euro sekarang.
    """
    pengaturan = pengaturan or ambil_pengaturan()
    with open(pengaturan.path_penyesuaian_harga, encoding="utf-8") as f:
        data = json.load(f)

    bulanan = list(data["hicp"]["bulanan_tahun_dasar"].values())
    rata_rata_dasar = sum(bulanan) / len(bulanan)
    indeks_terkini = data["hicp"]["terkini"]["indeks"]
    faktor_dari_data = indeks_terkini / rata_rata_dasar

    # Inflasi tahunan rata-rata sejak tahun dasar (dipakai sebagai asumsi awal
    # simulasi harga ke depan). Rata-rata indeks tahun dasar dianggap berada di
    # pertengahan tahun (bulan ke-6,5), lalu dihitung laju majemuk per tahun:
    #     (indeks_terkini / rata_rata_dasar)^(1 / jumlah_tahun) - 1
    tahun, bulan = (int(x) for x in data["hicp"]["terkini"]["periode"].split("-"))
    jumlah_tahun = (tahun - data["tahun_dasar_data"]) + (bulan - 6.5) / 12
    inflasi_tahunan = faktor_dari_data ** (1 / jumlah_tahun) - 1

    return {
        "tahun_dasar_data": data["tahun_dasar_data"],
        "alasan_tahun_dasar": data["alasan_tahun_dasar"],
        "hicp_rata_rata_tahun_dasar": rata_rata_dasar,
        "hicp_terkini": indeks_terkini,
        "periode_hicp_terkini": data["hicp"]["terkini"]["periode"],
        "sumber_hicp": data["hicp"]["sumber"],
        "faktor_inflasi": pengaturan.faktor_inflasi or faktor_dari_data,
        "faktor_inflasi_diubah_manual": pengaturan.faktor_inflasi is not None,
        "inflasi_tahunan_rata_rata_persen": inflasi_tahunan * 100,
        "rentang_tahun_inflasi": jumlah_tahun,
        "kurs_eur_idr": pengaturan.kurs_eur_idr or data["kurs_eur_idr"]["nilai"],
        "kurs_diubah_manual": pengaturan.kurs_eur_idr is not None,
        "sumber_kurs": data["kurs_eur_idr"]["sumber"],
        "tanggal_kurs": data["kurs_eur_idr"]["tanggal"],
    }
