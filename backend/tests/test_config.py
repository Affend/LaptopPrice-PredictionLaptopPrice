"""Pengujian pengaturan untuk deploy online."""

import pytest

from ml.config import Pengaturan


@pytest.mark.parametrize(
    "masuk, keluar",
    [
        ("postgres://u:p@host:5432/db", "postgresql+psycopg://u:p@host:5432/db"),
        ("postgresql://u:p@host/db?sslmode=require", "postgresql+psycopg://u:p@host/db?sslmode=require"),
        ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("sqlite:///laptopprice.db", "sqlite:///laptopprice.db"),
    ],
)
def test_alamat_database_dari_hosting_dinormalisasi(masuk, keluar):
    assert Pengaturan(database_url=masuk).database_url == keluar


def test_di_vercel_snapshot_disalin_ke_folder_sementara(tmp_path, monkeypatch):
    """Di Vercel (VERCEL=1) database snapshot disalin ke /tmp lalu dipakai."""
    from ml.config import FOLDER_SNAPSHOT

    if not (FOLDER_SNAPSHOT / "laptopprice.db").exists():
        pytest.skip("snapshot belum dibuat (python -m ml.snapshot)")
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("FOLDER_DB_SEMENTARA", str(tmp_path))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    url = Pengaturan(_env_file=None).database_url
    assert url == f"sqlite:///{(tmp_path / 'laptopprice.db').as_posix()}"
    assert (tmp_path / "laptopprice.db").stat().st_size == (FOLDER_SNAPSHOT / "laptopprice.db").stat().st_size


@pytest.mark.parametrize(
    "origin, boleh",
    [
        ("https://laptopprice-predictionlaptopprice.vercel.app", True),
        ("https://laptopprice-predictionlaptopprice-git-main-affend.vercel.app", True),
        ("https://situs-lain.vercel.app", False),
        ("https://laptopprice-predictionlaptopprice.vercel.app.penipu.com", False),
    ],
)
def test_cors_bawaan_mengizinkan_website_vercel(origin, boleh):
    from fastapi.testclient import TestClient

    from app.main import buat_app

    with TestClient(buat_app()) as c:
        r = c.get("/api/health", headers={"Origin": origin})
    assert (r.headers.get("access-control-allow-origin") == origin) is boleh
