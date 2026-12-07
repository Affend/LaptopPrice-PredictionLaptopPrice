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
