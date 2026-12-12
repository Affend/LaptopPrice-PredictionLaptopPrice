import type { Metadata } from "next";
import Navigasi from "@/components/Navigasi";
import "./globals.css";

export const metadata: Metadata = {
  title: "LaptopPrice — Prediksi Harga Laptop",
  description:
    "Sistem prediksi harga laptop berdasarkan spesifikasi menggunakan Regresi Linear Berganda (Tugas Besar Kecerdasan Buatan).",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html lang="id" className="h-full antialiased">
      <body className="flex min-h-full flex-col">
        <Navigasi />
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:py-10">{children}</main>
        <footer className="mt-8 border-t border-garis bg-white">
          <div className="mx-auto flex max-w-6xl flex-col gap-1 px-4 py-6 text-sm text-tinta-2 sm:flex-row sm:items-center sm:justify-between">
            <span>
              <b className="text-tinta">LaptopPrice</b> · Tugas Besar Kecerdasan Buatan
            </span>
            <span className="text-xs text-redup">Regresi Linear Berganda · Python (NumPy) · FastAPI · Next.js</span>
          </div>
        </footer>
      </body>
    </html>
  );
}
