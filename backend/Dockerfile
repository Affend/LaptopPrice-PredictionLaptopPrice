# Image backend: FastAPI + pipeline ML
FROM python:3.12-slim

# Python tidak menulis file .pyc & log langsung tampil (tidak ditahan buffer)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_DEFAULT_TIMEOUT=120 \
    PIP_RETRIES=10 \
    MPLBACKEND=Agg

WORKDIR /app

# 1) Pasang library dulu (lapisan ini di-cache selama requirements.txt tidak berubah).
#    Tahan koneksi lambat: batas waktu 120 detik, 10 kali coba ulang, dan file
#    unduhan disimpan di cache build (--mount=type=cache) sehingga jika build
#    gagal di tengah jalan, percobaan berikutnya tidak mengunduh ulang dari nol.
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements.txt

# 2) Salin kode, dataset, dan konfigurasi migrasi
COPY . .

# Jalankan sebagai user biasa (bukan root) demi keamanan
RUN useradd --create-home appuser && mkdir -p models outputs && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

# Saat container menyala: tunggu DB -> migrasi -> training jika perlu -> server API.
# Port diambil dari variabel PORT (diisi otomatis oleh layanan hosting seperti
# Render/Railway/Koyeb); jika tidak ada, memakai 8000.
CMD ["sh", "-c", "python siapkan.py && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
