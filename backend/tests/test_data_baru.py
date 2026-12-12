"""Tes pemeriksaan & pengujian model dengan data laptop baru (ml/validasi_data_baru.py)."""

import numpy as np
import pandas as pd
import pytest

from ml.config import FOLDER_DATA
from ml.preprocessing import ekstrak_fitur
from ml.validasi_data_baru import KOLOM_TEMPLATE, periksa_data_baru, uji_model


def _contoh_csv(n: int = 6) -> pd.DataFrame:
    """Baris ASLI dari dataset (bukan data karangan), diberi kolom sumber untuk tes."""
    df = pd.read_csv(FOLDER_DATA / "laptop_price_idr.csv").head(n).drop(columns=["Price (Euro)"])
    df["Tanggal_Harga"] = "2026-12-01"
    df["Sumber_URL"] = "https://contoh.test/produk"
    return df[KOLOM_TEMPLATE]


def test_template_berisi_header_yang_benar():
    header = (FOLDER_DATA / "template_data_baru.csv").read_text(encoding="utf-8").strip().split(",")
    assert header == KOLOM_TEMPLATE


def test_baris_bermasalah_dilewati_dengan_alasan():
    df = _contoh_csv()
    df.loc[1, "Price (IDR)"] = None
    df.loc[2, "Tanggal_Harga"] = "01/12/2026"
    df.loc[3, "Sumber_URL"] = "tokopedia"
    df.loc[4, "Memory"] = "banyak"
    bersih, masalah = periksa_data_baru(df)
    assert len(bersih) == 2
    assert [m["baris_csv"] for m in masalah] == [3, 4, 5, 6]
    assert "format spesifikasi" in masalah[3]["alasan"][0]


def test_kolom_hilang_ditolak():
    with pytest.raises(ValueError, match="Sumber_URL"):
        periksa_data_baru(_contoh_csv().drop(columns=["Sumber_URL"]))


def test_uji_model_sama_dengan_prediksi_langsung(hasil_training):
    _, model_terlatih = hasil_training
    model = model_terlatih["ols_normal_equation"]
    bersih, masalah = periksa_data_baru(_contoh_csv())
    assert masalah == []
    hasil = uji_model(bersih, model, rmse_log_cv=0.2)
    assert hasil["jumlah"] == 6
    p = hasil["per_laptop"][0]
    assert p["seri"] == "Apple Macbook"
    langsung = model.predict_harga(ekstrak_fitur(bersih))[0]
    assert p["prediksi_rp"] == pytest.approx(langsung)
    assert p["selisih_persen"] == pytest.approx((p["prediksi_rp"] / p["harga_aktual_rp"] - 1) * 100)
    assert np.isfinite(hasil["metrik"]["mape"])
