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
