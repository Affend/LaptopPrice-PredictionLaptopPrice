"""
snapshot.py — Membuat "snapshot" database + model untuk deploy serverless (Vercel).

Di Vercel tidak ada server yang selalu hidup dan sistem filenya hanya bisa
ditulis di /tmp, sehingga training tidak dijalankan di sana. Sebagai gantinya,
hasil training disiapkan di laptop lalu ikut di-commit:

    backend/snapshot/laptopprice.db         database SQLite berisi hasil evaluasi
    backend/snapshot/models/v1/*.joblib     file model

Saat API berjalan di Vercel, database ini disalin ke /tmp lalu dipakai
(lihat ml/config.py). Angkanya identik dengan training biasa karena pipeline-nya
sama dan random_state tetap.

Cara membuat ulang (dari folder backend):
    python -m ml.snapshot
"""

from __future__ import annotations

import shutil

from alembic import command
from alembic.config import Config
from sqlalchemy.orm import sessionmaker

from db import repository
from db.database import buat_engine
from ml.config import FOLDER_BACKEND, FOLDER_SNAPSHOT
from ml.train import jalankan_pipeline


def main() -> None:
    if FOLDER_SNAPSHOT.exists():
        shutil.rmtree(FOLDER_SNAPSHOT)
    FOLDER_SNAPSHOT.mkdir(parents=True)
    url = f"sqlite:///{(FOLDER_SNAPSHOT / 'laptopprice.db').as_posix()}"

    # 1. tabel dibuat lewat migrasi yang sama dengan database biasa
    konfigurasi = Config(str(FOLDER_BACKEND / "alembic.ini"))
    konfigurasi.set_main_option("sqlalchemy.url", url)
    command.upgrade(konfigurasi, "head")

    # 2. training + simpan sebagai versi 1
    hasil, model_terlatih = jalankan_pipeline()
    engine = buat_engine(url)
    with sessionmaker(bind=engine, expire_on_commit=False)() as session:
        run = repository.simpan_hasil_training(session, hasil, model_terlatih, FOLDER_SNAPSHOT / "models")
        aktif = repository.ambil_model_aktif(session)
        print(f"Snapshot versi {run.id}; model aktif {aktif.nama_model}; file {aktif.path_file}")
    engine.dispose()


if __name__ == "__main__":
    main()
