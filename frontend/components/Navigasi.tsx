"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { useApi } from "@/lib/api";
import type { Health } from "@/lib/tipe";

const MENU = [
  { href: "/", label: "Beranda" },
  { href: "/eksplorasi", label: "Eksplorasi Data" },
  { href: "/prediksi", label: "Prediksi Harga" },
  { href: "/evaluasi", label: "Validasi & Evaluasi" },
  { href: "/metode", label: "Penjelasan Metode" },
];

/** Indikator kecil: apakah backend & model aktif siap. Diperiksa ulang tiap 10 detik. */
function StatusBackend() {
  const { terakhir, memuat, muatUlang } = useApi<Health>("/api/health");
  useEffect(() => {
    const id = setInterval(muatUlang, 10_000);
    return () => clearInterval(id);
  }, [muatUlang]);
  // pakai hasil pemeriksaan terakhir agar indikator tidak berkedip saat memeriksa ulang
  const data = terakhir?.data;
  const galat = terakhir?.galat;
  let teks = "Memeriksa backend…";
  let gaya = "border-garis bg-halaman text-tinta-2";
  let titik = "bg-sumbu";
  if (galat) {
    teks = "Backend tidak terhubung";
    gaya = "border-red-200 bg-red-50 text-merah";
    titik = "bg-merah";
  } else if (data) {
    teks = data.status === "ok" ? `Model aktif v${data.model_aktif?.nomor_versi}` : "Backend tanpa model aktif";
    gaya = data.status === "ok" ? "border-green-200 bg-green-50 text-baik" : "border-amber-200 bg-amber-50 text-amber-800";
    titik = data.status === "ok" ? "bg-baik" : "bg-peringatan";
  }
  return (
    <span
      className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-2.5 py-1 text-xs font-medium ${gaya}`}
      aria-live="polite"
      title={memuat ? "" : teks}
    >
      <span className={`h-2 w-2 rounded-full ${titik}`} aria-hidden />
      {teks}
    </span>
  );
}

function Logo() {
  return (
    <Link href="/" className="flex items-center gap-2 font-bold tracking-tight text-tinta">
      <span aria-hidden className="flex h-8 w-8 items-center justify-center rounded-lg bg-biru text-white shadow-sm">
        <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round" strokeLinejoin="round">
          <rect x="3" y="4" width="18" height="12" rx="1.5" />
          <path d="M2 20h20" />
          <path d="M7 12l3-3 2 2 4-4" />
        </svg>
      </span>
      <span className="text-[1.05rem]">
        Laptop<span className="text-biru">Price</span>
      </span>
    </Link>
  );
}

export default function Navigasi() {
  const pathname = usePathname();
  const [buka, setBuka] = useState(false);
  const aktif = (href: string) => (href === "/" ? pathname === "/" : pathname.startsWith(href));

  return (
    <header className="sticky top-0 z-30 border-b border-garis bg-white/90 backdrop-blur">
      <div className="mx-auto flex max-w-6xl items-center gap-4 px-4 py-3">
        <Logo />
        <nav className="ml-4 hidden flex-1 items-center gap-1 lg:flex" aria-label="Menu utama">
          {MENU.map((m) => (
            <Link
              key={m.href}
              href={m.href}
              aria-current={aktif(m.href) ? "page" : undefined}
              className={`whitespace-nowrap rounded-lg px-3 py-2 text-sm font-medium transition-colors ${
                aktif(m.href) ? "bg-biru-muda text-biru-tua" : "text-tinta-2 hover:bg-halaman hover:text-tinta"
              }`}
            >
              {m.label}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex items-center gap-2">
          <span className="hidden sm:inline-flex">
            <StatusBackend />
          </span>
          <button
            type="button"
            onClick={() => setBuka((b) => !b)}
            className="rounded-lg border border-garis p-2 text-tinta-2 hover:bg-halaman lg:hidden"
            aria-expanded={buka}
            aria-label="Buka menu"
          >
            <svg viewBox="0 0 24 24" className="h-5 w-5" fill="none" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
              {buka ? <path d="M6 6l12 12M18 6L6 18" /> : <path d="M4 7h16M4 12h16M4 17h16" />}
            </svg>
          </button>
        </div>
      </div>
      {buka && (
        <nav className="border-t border-garis bg-white px-4 pb-3 pt-2 lg:hidden" aria-label="Menu utama (ponsel)">
          <div className="mb-2 sm:hidden">
            <StatusBackend />
          </div>
          {MENU.map((m) => (
            <Link
              key={m.href}
              href={m.href}
              onClick={() => setBuka(false)}
              aria-current={aktif(m.href) ? "page" : undefined}
              className={`block rounded-lg px-3 py-2.5 text-sm font-medium ${
                aktif(m.href) ? "bg-biru-muda text-biru-tua" : "text-tinta-2 hover:bg-halaman"
              }`}
            >
              {m.label}
            </Link>
          ))}
        </nav>
      )}
    </header>
  );
}
