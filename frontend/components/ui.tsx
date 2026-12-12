/**
 * ui.tsx — Komponen tampilan dasar yang dipakai di semua halaman.
 */

import type { ReactNode } from "react";
import { alamatApi, GalatApi } from "@/lib/api";

export function JudulHalaman({
  judul,
  keterangan,
  label,
}: {
  judul: string;
  keterangan?: ReactNode;
  label?: string;
}) {
  return (
    <header className="mb-8 rounded-2xl border border-biru/15 bg-gradient-to-br from-biru-muda via-white to-white px-5 py-6 shadow-kartu sm:px-8 sm:py-8">
      {label && <p className="mb-2 text-xs font-semibold uppercase tracking-wider text-biru">{label}</p>}
      <h1 className="text-2xl font-bold tracking-tight text-tinta sm:text-3xl">{judul}</h1>
      {keterangan && <p className="mt-3 max-w-3xl text-[0.95rem] text-tinta-2">{keterangan}</p>}
    </header>
  );
}

export function Kartu({
  judul,
  keterangan,
  children,
  id,
  aksi,
  nomor,
}: {
  judul?: string;
  keterangan?: ReactNode;
  children: ReactNode;
  id?: string;
  aksi?: ReactNode;
  /** nomor bagian (opsional), tampil sebagai lingkaran di depan judul */
  nomor?: number;
}) {
  return (
    <section id={id} className="scroll-mt-32 rounded-2xl border border-garis bg-permukaan p-5 shadow-kartu sm:p-7">
      {(judul || aksi) && (
        <div className="mb-5 flex flex-wrap items-start justify-between gap-3 border-b border-garis pb-4">
          <div className="flex gap-3">
            {nomor !== undefined ? (
              <span className="mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-full bg-biru text-sm font-semibold text-white">
                {nomor}
              </span>
            ) : (
              judul && <span aria-hidden className="mt-1 h-5 w-1 shrink-0 rounded-full bg-biru" />
            )}
            <div>
              {judul && <h2 className="text-lg font-semibold leading-snug text-tinta sm:text-xl">{judul}</h2>}
              {keterangan && <div className="mt-1.5 max-w-3xl text-sm leading-relaxed text-tinta-2">{keterangan}</div>}
            </div>
          </div>
          {aksi}
        </div>
      )}
      {children}
    </section>
  );
}

export function StatTile({
  label,
  nilai,
  catatan,
  aksen = false,
}: {
  label: string;
  nilai: ReactNode;
  catatan?: ReactNode;
  /** true: tile disorot (latar biru muda) */
  aksen?: boolean;
}) {
  return (
    <div
      className={`rounded-2xl border p-4 shadow-kartu sm:p-5 ${
        aksen ? "border-biru/25 bg-biru-muda" : "border-garis bg-permukaan"
      }`}
    >
      <div className="text-xs font-semibold uppercase tracking-wide text-tinta-2">{label}</div>
      <div className="angka mt-1.5 text-2xl font-bold text-tinta sm:text-[1.7rem]">{nilai}</div>
      {catatan && <div className="mt-1 text-xs leading-snug text-redup">{catatan}</div>}
    </div>
  );
}

export function Memuat({ teks = "Memuat data dari backend…" }: { teks?: string }) {
  return (
    <div role="status" className="flex items-center gap-3 rounded-2xl border border-garis bg-permukaan p-6 text-tinta-2 shadow-kartu">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-sumbu border-t-biru" aria-hidden />
      {teks}
    </div>
  );
}

/** Pesan galat yang menjelaskan apa yang harus dilakukan pengguna. */
export function PesanGalat({ galat, onCobaLagi }: { galat: GalatApi; onCobaLagi?: () => void }) {
  const backendMati = galat.status === 0;
  const API_URL = alamatApi();
  // Website dibuka dari domain online (mis. Vercel) tetapi backend tidak terjangkau:
  // alamat API masih localhost, atau tunnel di laptop pemilik sedang tidak menyala.
  const apiLokal = /localhost|127\.0\.0\.1/.test(API_URL);
  const situsOnline =
    typeof window !== "undefined" && !/^(localhost|127\.0\.0\.1)$/.test(window.location.hostname);
  // Backend berjalan di domain yang sama (Vercel): biasanya server sedang dinyalakan
  const backendSatuDomain = situsOnline && API_URL === window.location.origin;
  if (backendMati && backendSatuDomain) {
    return (
      <div role="alert" className="rounded-xl border border-peringatan bg-peringatan-muda p-5 text-sm">
        <p className="font-semibold text-tinta">Server backend belum menjawab</p>
        <p className="mt-2 text-tinta-2">
          Server sedang dinyalakan atau koneksi terputus. Tunggu beberapa detik lalu tekan <b>Coba lagi</b>.
        </p>
        {onCobaLagi && (
          <button onClick={onCobaLagi} className="mt-3 rounded-lg border border-sumbu bg-white px-3 py-1.5 font-medium hover:bg-halaman">
            Coba lagi
          </button>
        )}
      </div>
    );
  }
  if (backendMati && situsOnline) {
    return (
      <div role="alert" className="rounded-xl border border-peringatan bg-peringatan-muda p-5 text-sm">
        <p className="font-semibold text-tinta">
          {apiLokal ? "Website ini belum terhubung ke backend" : "Backend sedang tidak aktif"}
        </p>
        <p className="mt-2 text-tinta-2">
          {apiLokal ? (
            <>
              Frontend sudah online, tetapi alamat API-nya masih <code className="rounded bg-white px-1">{API_URL}</code>{" "}
              (komputer lokal).
            </>
          ) : (
            <>
              Backend di <code className="rounded bg-white px-1">{API_URL}</code> tidak menjawab. Backend dijalankan dari laptop
              pemilik proyek lewat tunnel, jadi hanya aktif saat laptop dan tunnel menyala.
            </>
          )}{" "}
          Pemilik proyek: jalankan backend + Cloudflare Tunnel, lalu buka website ini dengan{" "}
          <code className="rounded bg-white px-1">?api=https://alamat-tunnel.trycloudflare.com</code> (panduan di README bagian
          “Cloudflare Tunnel”).
        </p>
        {onCobaLagi && (
          <button onClick={onCobaLagi} className="mt-3 rounded-lg border border-sumbu bg-white px-3 py-1.5 font-medium hover:bg-halaman">
            Coba lagi
          </button>
        )}
      </div>
    );
  }
  return (
    <div role="alert" className="rounded-xl border border-merah/40 bg-red-50 p-5">
      <div className="flex items-start gap-3">
        <span aria-hidden className="mt-0.5 text-merah">⛔</span>
        <div className="space-y-2 text-sm">
          <p className="font-semibold text-tinta">{backendMati ? "Backend tidak dapat dihubungi" : galat.message}</p>
          {backendMati ? (
            <>
              <p className="text-tinta-2">
                Website ini mengambil semua data dari API di <code className="rounded bg-white px-1">{API_URL}</code>.
                Pastikan backend sudah dijalankan:
              </p>
              <pre className="overflow-x-auto rounded bg-white p-2 text-xs">
                cd backend{"\n"}.venv\Scripts\activate{"\n"}uvicorn app.main:app --port 8000
              </pre>
              <p className="text-tinta-2">Atau dengan Docker: <code className="rounded bg-white px-1">docker compose up</code></p>
            </>
          ) : (
            galat.status > 0 && <p className="text-tinta-2">Kode status HTTP: {galat.status}</p>
          )}
          {galat.rincian.length > 0 && (
            <ul className="list-disc pl-5 text-tinta-2">
              {galat.rincian.map((r, i) => (
                <li key={i}>
                  <b>{r.kolom}</b>: {r.pesan}
                </li>
              ))}
            </ul>
          )}
          {onCobaLagi && (
            <button
              onClick={onCobaLagi}
              className="rounded-lg border border-sumbu bg-white px-3 py-1.5 font-medium hover:bg-halaman"
            >
              Coba lagi
            </button>
          )}
        </div>
      </div>
    </div>
  );
}

/** Menampilkan status memuat / galat. Mengembalikan null jika data sudah ada. */
export function StatusApi({
  memuat,
  galat,
  muatUlang,
  teks,
}: {
  memuat: boolean;
  galat?: GalatApi;
  muatUlang?: () => void;
  teks?: string;
}) {
  if (galat) return <PesanGalat galat={galat} onCobaLagi={muatUlang} />;
  if (memuat) return <Memuat teks={teks} />;
  return null;
}

export function KotakInfo({
  jenis = "info",
  judul,
  children,
}: {
  jenis?: "info" | "peringatan";
  judul?: string;
  children: ReactNode;
}) {
  const gaya =
    jenis === "peringatan" ? "border-peringatan bg-peringatan-muda" : "border-biru/30 bg-biru-muda";
  return (
    <div className={`rounded-lg border p-4 text-sm ${gaya}`}>
      <div className="flex gap-2">
        <span aria-hidden>{jenis === "peringatan" ? "⚠️" : "ℹ️"}</span>
        <div className="space-y-1">
          {judul && <p className="font-semibold">{judul}</p>}
          <div className="text-tinta-2">{children}</div>
        </div>
      </div>
    </div>
  );
}

export function Lencana({ children, warna = "abu" }: { children: ReactNode; warna?: "abu" | "biru" | "hijau" }) {
  const gaya = {
    abu: "bg-halaman text-tinta-2 border-garis",
    biru: "bg-biru-muda text-biru-tua border-biru/30",
    hijau: "bg-green-50 text-baik border-green-200",
  }[warna];
  return <span className={`inline-block rounded-full border px-2 py-0.5 text-xs font-medium ${gaya}`}>{children}</span>;
}
