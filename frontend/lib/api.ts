"use client";

/**
 * api.ts — Cara frontend mengambil data dari backend FastAPI.
 *
 * Semua angka yang tampil di website berasal dari sini (tidak ada angka hasil
 * yang ditulis manual di halaman).
 *
 * Alamat backend ditentukan dengan urutan:
 * 1. Parameter URL ?api=https://... (mis. alamat Cloudflare Tunnel). Alamat ini
 *    disimpan di browser (localStorage) sehingga cukup dibuka sekali.
 *    ?api=reset menghapusnya kembali.
 * 2. Alamat yang tersimpan di browser dari langkah 1.
 * 3. Variabel NEXT_PUBLIC_API_URL saat build, jika diisi.
 * 4. Jika website dibuka dari domain online (mis. Vercel): domain yang SAMA
 *    (backend FastAPI berjalan di Vercel dan melayani /api/...).
 * 5. Selain itu (laptop): http://localhost:8000.
 */

import { useCallback, useEffect, useState } from "react";

const API_URL_ENV = process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "");
export const API_URL_BAWAAN = API_URL_ENV ?? "http://localhost:8000";
// "_v2": alamat tunnel lama yang mungkin masih tersimpan di browser diabaikan,
// sehingga pengunjung langsung memakai backend di Vercel.
const KUNCI_SIMPAN = "laptopprice_api_url_v2";

/** Alamat bawaan saat tidak ada ?api= yang tersimpan. */
function alamatBawaan(): string {
  if (API_URL_ENV) return API_URL_ENV;
  const lokal = /^(localhost|127\.0\.0\.1)$/.test(window.location.hostname);
  return lokal ? "http://localhost:8000" : window.location.origin;
}

function alamatSah(teks: string): string | null {
  try {
    const url = new URL(teks);
    const lokal = url.hostname === "localhost" || url.hostname === "127.0.0.1";
    if (url.protocol === "https:" || (url.protocol === "http:" && lokal)) return url.origin;
  } catch {
    /* bukan URL */
  }
  return null;
}

/** Alamat backend yang sedang dipakai (lihat urutan di atas). */
export function alamatApi(): string {
  if (typeof window === "undefined") return API_URL_BAWAAN;
  const param = new URLSearchParams(window.location.search).get("api");
  if (param === "reset") {
    localStorage.removeItem(KUNCI_SIMPAN);
  } else if (param) {
    const sah = alamatSah(param);
    if (sah) localStorage.setItem(KUNCI_SIMPAN, sah);
  }
  return localStorage.getItem(KUNCI_SIMPAN) ?? alamatBawaan();
}

/** true jika alamat backend diatur lewat ?api= (bukan bawaan build). */
export function alamatApiDiatur(): boolean {
  return typeof window !== "undefined" && localStorage.getItem(KUNCI_SIMPAN) !== null;
}

/** Galat dari API, membawa kode status HTTP (0 = backend tidak bisa dihubungi). */
export class GalatApi extends Error {
  constructor(
    message: string,
    public status: number,
    public rincian: { kolom: string; pesan: string }[] = [],
  ) {
    super(message);
  }
}

async function bacaGalat(respons: Response): Promise<GalatApi> {
  let badan: unknown = null;
  try {
    badan = await respons.json();
  } catch {
    /* badan bukan JSON */
  }
  const detail = (badan as { detail?: unknown } | null)?.detail;
  if (typeof detail === "string") return new GalatApi(detail, respons.status);
  if (detail && typeof detail === "object" && "pesan" in detail) {
    const d = detail as { pesan: string; kesalahan?: { kolom: string; pesan: string }[] };
    return new GalatApi(d.pesan, respons.status, d.kesalahan ?? []);
  }
  return new GalatApi(`Backend menjawab dengan status ${respons.status}.`, respons.status);
}

async function kirim<T>(path: string, init?: RequestInit): Promise<T> {
  let respons: Response;
  const alamat = alamatApi();
  try {
    respons = await fetch(`${alamat}${path}`, { cache: "no-store", ...init });
  } catch {
    throw new GalatApi(`Backend tidak dapat dihubungi di ${alamat}.`, 0);
  }
  if (!respons.ok) throw await bacaGalat(respons);
  return (await respons.json()) as T;
}

export function ambilJson<T>(path: string): Promise<T> {
  return kirim<T>(path);
}

export function kirimJson<T>(path: string, data: unknown): Promise<T> {
  return kirim<T>(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(data),
  });
}

/**
 * Hook React untuk mengambil data GET.
 * - `memuat` true selama permintaan untuk `path` saat ini belum selesai.
 * - `galat` berisi pesan jika backend mati / menjawab galat.
 * - `muatUlang()` mengulang permintaan (tombol "Coba lagi").
 * path = null berarti belum perlu mengambil apa pun.
 */
export function useApi<T>(path: string | null) {
  const [hasil, setHasil] = useState<{ kunci: string; data?: T; galat?: GalatApi } | null>(null);
  const [percobaan, setPercobaan] = useState(0);
  const kunci = path === null ? null : `${path}#${percobaan}`;

  useEffect(() => {
    if (path === null || kunci === null) return;
    let dibatalkan = false;
    ambilJson<T>(path)
      .then((data) => !dibatalkan && setHasil({ kunci, data }))
      .catch((e: unknown) => {
        if (dibatalkan) return;
        const galat = e instanceof GalatApi ? e : new GalatApi(String(e), -1);
        setHasil({ kunci, galat });
      });
    return () => {
      dibatalkan = true;
    };
  }, [path, kunci]);

  const muatUlang = useCallback(() => setPercobaan((n) => n + 1), []);
  const selesai = hasil !== null && hasil.kunci === kunci;
  return {
    data: selesai ? hasil.data : undefined,
    galat: selesai ? hasil.galat : undefined,
    memuat: path !== null && !selesai,
    muatUlang,
    /** hasil permintaan terakhir yang sudah selesai (tetap ada selama memuat ulang) */
    terakhir: hasil,
  };
}
